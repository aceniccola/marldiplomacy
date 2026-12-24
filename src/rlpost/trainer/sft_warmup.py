"""Fast LoRA SFT warmup trainer on synthetic T2/T3 trajectories (Phase 2)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from rlpost.trainer.config import load_sft_config


def run_sft_warmup(config_path: str | Path) -> str:
    cfg = load_sft_config(config_path)
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "PyTorch, transformers, and peft are required for SFT warmup. "
            "Install with: uv sync --extra train"
        ) from exc

    records = [
        json.loads(line)
        for line in Path(cfg.data_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"No SFT records found in {cfg.data_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.model.base_model,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=cfg.model.lora_r,
        lora_alpha=cfg.model.lora_alpha,
        lora_dropout=cfg.model.lora_dropout,
        target_modules=cfg.model.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if cfg.use_8bit_adam and device.type == "cuda":
        try:
            import bitsandbytes as bnb

            optimizer = bnb.optim.AdamW8bit(trainable, lr=cfg.learning_rate)
        except ImportError:
            optimizer = torch.optim.AdamW(trainable, lr=cfg.learning_rate)
    else:
        optimizer = torch.optim.AdamW(trainable, lr=cfg.learning_rate)

    rng = random.Random(cfg.seed)
    eos = tokenizer.eos_token or ""

    def encode_record(rec: dict[str, str]) -> tuple[list[int], list[int]]:
        if getattr(tokenizer, "chat_template", None):
            prompt_str = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": rec["system"]},
                    {"role": "user", "content": rec["prompt"]},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt_str = f"{rec['system']}\n\n{rec['prompt']}\n"
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        c_ids = tokenizer.encode(rec["completion"] + eos, add_special_tokens=False)
        full = (p_ids + c_ids)[: cfg.max_seq_len]
        labels = ([-100] * len(p_ids) + c_ids)[: cfg.max_seq_len]
        return full, labels

    encoded = [encode_record(r) for r in records]
    model.train()

    for epoch in range(cfg.epochs):
        rng.shuffle(encoded)
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        steps = 0
        accum = 0

        for start in range(0, len(encoded), cfg.batch_size):
            chunk = encoded[start : start + cfg.batch_size]
            max_len = max(len(x[0]) for x in chunk)
            input_ids = torch.full((len(chunk), max_len), tokenizer.pad_token_id, dtype=torch.long)
            attention_mask = torch.zeros((len(chunk), max_len), dtype=torch.long)
            labels = torch.full((len(chunk), max_len), -100, dtype=torch.long)
            for i, (ids, lbl) in enumerate(chunk):
                L = len(ids)
                input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
                attention_mask[i, :L] = 1
                labels[i, :L] = torch.tensor(lbl, dtype=torch.long)

            out = model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                labels=labels.to(device),
            )
            (out.loss / cfg.grad_accum_steps).backward()
            total_loss += float(out.loss.detach().cpu())
            steps += 1
            accum += 1

            if accum >= cfg.grad_accum_steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum = 0

        if accum > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        print(f"[SFT Epoch {epoch + 1}/{cfg.epochs}] mean_loss={total_loss / max(1, steps):.4f}")

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    print(f"Saved SFT warmup LoRA adapter to {out_dir.resolve()}")
    return str(out_dir.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 LoRA SFT warmup.")
    parser.add_argument("--config", type=str, default="configs/phase2_sft.yaml")
    args = parser.parse_args()
    run_sft_warmup(args.config)


if __name__ == "__main__":
    main()
