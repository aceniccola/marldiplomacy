"""PyTorch + PEFT LoRA GRPO / Dr. GRPO trainer for single RTX 5090 (32GB VRAM).

Key properties:
- Trains only LoRA weights (r=16/32, alpha=2*r, all linear projections).
- Uses 8-bit AdamW (bitsandbytes) for tiny optimizer footprint.
- Zero-cost reference model for KL penalty via `model.disable_adapter()`.
- Recomputes exact `old_logprobs` inside PyTorch before clipped epochs to avoid
  vLLM/PyTorch numerical drift.
- Supports Dr. GRPO constant-length normalization to prevent verbosity hacking
  inside `<think>` blocks on losing trajectories.
"""

from __future__ import annotations

import gc
import random
from pathlib import Path
from typing import Any

from rlpost.orchestrator.buffer import Transition
from rlpost.trainer.config import ModelSettings, RLSettings


class LoRAGRPOTrainer:
    """Single-GPU PEFT LoRA trainer implementing clipped GRPO / Dr. GRPO with KL penalty."""

    def __init__(
        self,
        model_cfg: ModelSettings,
        rl_cfg: RLSettings,
        max_completion_tokens: int = 384,
        device: str = "cuda",
    ) -> None:
        try:
            import torch
            import torch.nn.functional as F
            from peft import LoraConfig, PeftModel, get_peft_model
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "PyTorch, transformers, and peft are required for LoRAGRPOTrainer. "
                "Install with: uv sync --extra train"
            ) from exc

        self.torch = torch
        self.F = F
        self.model_cfg = model_cfg
        self.rl_cfg = rl_cfg
        self.max_completion_tokens = max_completion_tokens
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_cfg.base_model,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        base_model = AutoModelForCausalLM.from_pretrained(
            model_cfg.base_model,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        base_model.config.use_cache = False

        if model_cfg.init_adapter_path:
            self.model = PeftModel.from_pretrained(
                base_model,
                model_cfg.init_adapter_path,
                is_trainable=True,
            )
        else:
            lora_cfg = LoraConfig(
                r=model_cfg.lora_r,
                lora_alpha=model_cfg.lora_alpha,
                lora_dropout=model_cfg.lora_dropout,
                target_modules=model_cfg.target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.model = get_peft_model(base_model, lora_cfg)

        self.model.gradient_checkpointing_enable()
        if hasattr(self.model, "enable_input_require_grads"):
            self.model.enable_input_require_grads()
        self.model.to(self.device)

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = self._build_optimizer(trainable_params)
        self._on_gpu = self.device.type == "cuda"

    def _build_optimizer(self, params: list[Any]) -> Any:
        if self.rl_cfg.use_8bit_adam and self.device.type == "cuda":
            try:
                import bitsandbytes as bnb

                return bnb.optim.AdamW8bit(
                    params,
                    lr=self.rl_cfg.learning_rate,
                    weight_decay=self.rl_cfg.weight_decay,
                )
            except ImportError:
                pass
        return self.torch.optim.AdamW(
            params,
            lr=self.rl_cfg.learning_rate,
            weight_decay=self.rl_cfg.weight_decay,
        )

    def offload_to_cpu(self) -> None:
        """Move model weights to CPU RAM while vLLM runs rollouts."""
        if not self._on_gpu:
            return
        self.model.to("cpu")
        self._on_gpu = False
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def load_to_gpu(self) -> None:
        """Move model weights back to GPU for the RL update phase."""
        if self._on_gpu or self.device.type != "cuda":
            return
        self.model.to(self.device)
        self._on_gpu = True

    def save_adapter(self, save_dir: str | Path) -> str:
        """Save only the lightweight LoRA adapter weights (<1s)."""
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(out))
        return str(out.resolve())

    def _prepare_sequences(
        self,
        transitions: list[Transition],
    ) -> list[dict[str, Any]]:
        """Ensure every transition has prompt_ids and completion_ids."""
        samples: list[dict[str, Any]] = []
        for tr in transitions:
            if tr.prompt_ids and tr.completion_ids:
                p_ids = tr.prompt_ids
                c_ids = tr.completion_ids
            else:
                p_ids = self.tokenizer.encode(tr.prompt_text, add_special_tokens=True)
                c_ids = self.tokenizer.encode(tr.completion_text, add_special_tokens=False)
            if not c_ids:
                continue
            samples.append(
                {
                    "prompt_ids": p_ids,
                    "completion_ids": c_ids,
                    "advantage": float(tr.advantage),
                }
            )
        return samples

    def _collate_microbatch(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        torch = self.torch
        pad_id = self.tokenizer.pad_token_id
        seqs = [s["prompt_ids"] + s["completion_ids"] for s in batch]
        max_len = max(len(seq) for seq in seqs)

        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        comp_mask = torch.zeros((len(batch), max_len - 1), dtype=torch.float32)

        for i, (s, seq) in enumerate(zip(batch, seqs, strict=True)):
            L = len(seq)
            p_len = len(s["prompt_ids"])
            input_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, :L] = 1
            # Shifted targets at index j correspond to token j+1.
            # Completion tokens start at index p_len, so shifted positions are [p_len-1 : L-1].
            start = max(0, p_len - 1)
            end = L - 1
            if end > start:
                comp_mask[i, start:end] = 1.0

        advantages = torch.tensor([s["advantage"] for s in batch], dtype=torch.float32)
        return {
            "input_ids": input_ids.to(self.device),
            "attention_mask": attention_mask.to(self.device),
            "comp_mask": comp_mask.to(self.device),
            "advantages": advantages.to(self.device),
        }

    def _token_logprobs(self, input_ids: Any, attention_mask: Any) -> Any:
        """Compute per-token log probabilities log p(x_{t+1} | x_{<=t})."""
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits[:, :-1, :].float()
        targets = input_ids[:, 1:]
        log_probs = self.F.log_softmax(logits, dim=-1)
        return self.torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

    def update(self, transitions: list[Transition]) -> dict[str, float]:
        """Run exact logprob caching + clipped GRPO / Dr. GRPO LoRA updates."""
        torch = self.torch
        self.load_to_gpu()
        samples = self._prepare_sequences(transitions)
        if not samples:
            return {"loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "num_samples": 0.0}

        mb_size = self.rl_cfg.micro_batch_size

        # Phase A: Recompute exact old_logprobs & free reference logprobs (disable_adapter)
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(samples), mb_size):
                chunk = samples[start : start + mb_size]
                batch = self._collate_microbatch(chunk)
                old_lp = self._token_logprobs(batch["input_ids"], batch["attention_mask"])
                with self.model.disable_adapter():
                    ref_lp = self._token_logprobs(batch["input_ids"], batch["attention_mask"])
                old_lp_cpu = old_lp.cpu()
                ref_lp_cpu = ref_lp.cpu()
                for i, item in enumerate(chunk):
                    seq_len = len(item["prompt_ids"]) + len(item["completion_ids"]) - 1
                    item["old_lp"] = old_lp_cpu[i, :seq_len]
                    item["ref_lp"] = ref_lp_cpu[i, :seq_len]

        # Phase B: Clipped surrogate + KL penalty epochs
        self.model.train()
        total_loss = 0.0
        total_kl = 0.0
        total_clip_frac = 0.0
        num_microbatches = 0

        self.optimizer.zero_grad(set_to_none=True)
        accum_counter = 0

        for _epoch in range(self.rl_cfg.ppo_epochs):
            indices = list(range(len(samples)))
            random.shuffle(indices)

            for start in range(0, len(indices), mb_size):
                chunk = [samples[idx] for idx in indices[start : start + mb_size]]
                batch = self._collate_microbatch(chunk)
                B, T = batch["comp_mask"].shape

                old_lp = torch.zeros((B, T), dtype=torch.float32, device=self.device)
                ref_lp = torch.zeros((B, T), dtype=torch.float32, device=self.device)
                for i, item in enumerate(chunk):
                    L = item["old_lp"].shape[0]
                    old_lp[i, :L] = item["old_lp"].to(self.device)
                    ref_lp[i, :L] = item["ref_lp"].to(self.device)

                new_lp = self._token_logprobs(batch["input_ids"], batch["attention_mask"])
                mask = batch["comp_mask"]
                adv = batch["advantages"].unsqueeze(-1)  # (B, 1)

                log_ratio = torch.clamp(new_lp - old_lp, -20.0, 20.0)
                ratio = torch.exp(log_ratio)
                clipped_ratio = torch.clamp(
                    ratio,
                    1.0 - self.rl_cfg.clip_eps,
                    1.0 + self.rl_cfg.clip_eps,
                )
                pg_loss_1 = -adv * ratio
                pg_loss_2 = -adv * clipped_ratio
                pg_loss_tok = torch.maximum(pg_loss_1, pg_loss_2)

                # Schulman unbiased KL estimator: exp(ref - new) - (ref - new) - 1
                kl_diff = torch.clamp(ref_lp - new_lp, -20.0, 20.0)
                kl_tok = torch.exp(kl_diff) - kl_diff - 1.0

                per_tok_loss = (pg_loss_tok + self.rl_cfg.kl_beta * kl_tok) * mask

                if self.rl_cfg.dr_grpo_length_norm:
                    # Dr. GRPO: divide by fixed constant L_max instead of per-sample length
                    denom = float(B * max(1, self.max_completion_tokens))
                    loss = per_tok_loss.sum() / denom
                else:
                    tok_counts = mask.sum(dim=-1).clamp(min=1.0)
                    loss = (per_tok_loss.sum(dim=-1) / tok_counts).mean()

                (loss / self.rl_cfg.grad_accum_steps).backward()
                accum_counter += 1

                if accum_counter >= self.rl_cfg.grad_accum_steps:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.rl_cfg.max_grad_norm,
                    )
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    accum_counter = 0

                with torch.no_grad():
                    mask_sum = mask.sum().clamp(min=1.0)
                    mean_kl = (kl_tok * mask).sum() / mask_sum
                    clipped = ((ratio - clipped_ratio).abs() > 1e-6).float()
                    clip_frac = (clipped * mask).sum() / mask_sum

                total_loss += float(loss.detach().cpu())
                total_kl += float(mean_kl.detach().cpu())
                total_clip_frac += float(clip_frac.detach().cpu())
                num_microbatches += 1

        if accum_counter > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.rl_cfg.max_grad_norm,
            )
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        denom = max(1, num_microbatches)
        return {
            "loss": total_loss / denom,
            "kl": total_kl / denom,
            "clip_frac": total_clip_frac / denom,
            "num_samples": float(len(samples)),
        }
