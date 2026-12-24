"""vLLM inference engine with multi-LoRA hot-swapping and Sleep Mode for a single 5090."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from rlpost.env import SYSTEM_PROMPT
from rlpost.orchestrator.runner import GenerationRequest, GenerationResponse
from rlpost.trainer.config import ModelSettings, VLLMSettings


class VLLMPolicyEngine:
    """High-throughput batched rollout engine backed by vLLM + multi-LoRA + Sleep Mode."""

    def __init__(
        self,
        model_cfg: ModelSettings,
        vllm_cfg: VLLMSettings,
    ) -> None:
        try:
            import torch
            from vllm import LLM, SamplingParams
            from vllm.lora.request import LoRARequest
        except ImportError as exc:
            raise ImportError(
                "vLLM and PyTorch are required for VLLMPolicyEngine. "
                "Install with: uv sync --extra train --extra vllm"
            ) from exc

        self._torch = torch
        self._SamplingParams = SamplingParams
        self._LoRARequest = LoRARequest
        self.model_cfg = model_cfg
        self.vllm_cfg = vllm_cfg
        self._is_sleeping = False

        # Monotonic ID map keyed by resolved adapter path so reloading updated weights
        # from a fresh directory/version always busts vLLM's LoRA cache.
        self._adapter_ids: dict[str, int] = {}
        self._next_adapter_id = 1

        self.llm = LLM(
            model=model_cfg.base_model,
            dtype="bfloat16",
            enable_lora=True,
            max_loras=vllm_cfg.max_loras,
            max_lora_rank=max(16, model_cfg.lora_r),
            enable_sleep_mode=True,
            enforce_eager=vllm_cfg.enforce_eager,
            gpu_memory_utilization=vllm_cfg.gpu_memory_utilization,
            max_model_len=vllm_cfg.max_model_len,
            trust_remote_code=True,
        )
        self.tokenizer = self.llm.get_tokenizer()

    def _format_prompt(self, raw_prompt: str) -> str:
        """Apply model chat template when available, else return raw prompt."""
        if getattr(self.tokenizer, "chat_template", None):
            # Split SYSTEM_PROMPT prefix if already prepended by runner
            if raw_prompt.startswith(SYSTEM_PROMPT):
                user_msg = raw_prompt[len(SYSTEM_PROMPT) :].strip()
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ]
            else:
                messages = [{"role": "user", "content": raw_prompt}]
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return raw_prompt

    def _make_lora_request(self, adapter_name: str, adapter_path: str | None) -> Any | None:
        if not adapter_path:
            return None
        resolved = str(Path(adapter_path).resolve())
        if resolved not in self._adapter_ids:
            self._adapter_ids[resolved] = self._next_adapter_id
            self._next_adapter_id += 1
        uid = self._adapter_ids[resolved]
        return self._LoRARequest(
            lora_name=f"{adapter_name}_{uid}",
            lora_int_id=uid,
            lora_path=resolved,
        )

    def sleep(self, level: int | None = None) -> None:
        """Put vLLM into sleep mode to release KV cache & offload weights for training."""
        if self._is_sleeping:
            return
        lvl = self.vllm_cfg.sleep_level if level is None else level
        self.llm.sleep(level=lvl)
        self._is_sleeping = True
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def wake_up(self) -> None:
        """Wake vLLM back up for the next batched rollout phase."""
        if not self._is_sleeping:
            return
        self.llm.wake_up()
        self._is_sleeping = False

    def generate_batch(
        self,
        requests: list[GenerationRequest],
        temperature: float | None = None,
    ) -> list[GenerationResponse]:
        """Generate completions for a heterogeneous batch of (prompt, LoRA adapter) requests."""
        if not requests:
            return []
        if self._is_sleeping:
            self.wake_up()

        temp = self.vllm_cfg.temperature if temperature is None else temperature
        sampling_params = self._SamplingParams(
            temperature=temp,
            top_p=self.vllm_cfg.top_p,
            max_tokens=self.vllm_cfg.max_completion_tokens,
            stop=["</orders>"],
            include_stop_str_in_output=True,
        )

        formatted_prompts = [self._format_prompt(req.prompt) for req in requests]
        lora_requests = [
            self._make_lora_request(req.adapter_name, req.adapter_path) for req in requests
        ]

        # vLLM accepts either None or a list of Optional[LoRARequest]
        has_any_lora = any(lr is not None for lr in lora_requests)
        outputs = self.llm.generate(
            formatted_prompts,
            sampling_params=sampling_params,
            lora_request=lora_requests if has_any_lora else None,
            use_tqdm=False,
        )

        responses: list[GenerationResponse] = []
        for out in outputs:
            cand = out.outputs[0]
            responses.append(
                GenerationResponse(
                    text=cand.text,
                    prompt_ids=list(out.prompt_token_ids or []),
                    completion_ids=list(cand.token_ids or []),
                )
            )
        return responses
