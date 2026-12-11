"""Training pipeline for midi-arranger-ai using LlamaForCausalLM."""

from __future__ import annotations

import argparse
import json
import math
import random
from contextlib import nullcontext
from pathlib import Path

import miditok
import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    get_cosine_schedule_with_warmup,
)

import config


class MidiSequenceDataset(Dataset):
    """PyTorch Dataset wrapping tokenized MIDI sequences."""

    def __init__(self, sequences: list[torch.Tensor], max_len: int) -> None:
        self.sequences = [seq[:max_len].long() for seq in sequences if len(seq) >= 2]

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.sequences[idx]


def make_collate_fn(pad_token_id: int, max_len: int):
    """Create a dynamic padding collate function for causal LM training."""

    def collate_fn(batch: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        batch_max_len = min(max(len(seq) for seq in batch), max_len)
        bsz = len(batch)

        input_ids = torch.full((bsz, batch_max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, batch_max_len), dtype=torch.long)
        labels = torch.full((bsz, batch_max_len), -100, dtype=torch.long)

        for i, seq in enumerate(batch):
            seq_trimmed = seq[:batch_max_len]
            seq_len = len(seq_trimmed)
            input_ids[i, :seq_len] = seq_trimmed
            attention_mask[i, :seq_len] = 1
            labels[i, :seq_len] = seq_trimmed

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return collate_fn


def detect_device_and_precision() -> tuple[torch.device, torch.dtype, bool]:
    """Automatically detect best device (CUDA/MPS/CPU) and mixed precision dtype."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if torch.cuda.is_bf16_supported():
            return device, torch.bfloat16, False
        return device, torch.float16, True
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps"), torch.float32, False
    return torch.device("cpu"), torch.float32, False


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_train_val(
    sequences: list[torch.Tensor],
    val_split: float,
    seed: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Split sequences into training and validation subsets safely."""
    indices = list(range(len(sequences)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    shuffled = [sequences[i] for i in indices]

    if len(shuffled) == 1:
        print(
            "[WARN] Dataset contains only 1 sequence chunk; using it for both train and val."
        )
        return shuffled, shuffled

    val_count = max(1, int(round(len(shuffled) * val_split)))
    val_count = min(val_count, len(shuffled) - 1)
    val_seqs = shuffled[:val_count]
    train_seqs = shuffled[val_count:]
    return train_seqs, val_seqs


def build_model(
    vocab_size: int,
    pad_token_id: int,
    bos_token_id: int,
    eos_token_id: int,
    resume_dir: Path | None = None,
) -> LlamaForCausalLM:
    """Create or resume a ~42M-parameter LlamaForCausalLM model."""
    if resume_dir is not None:
        print(f"Resuming model from checkpoint: {resume_dir}")
        return LlamaForCausalLM.from_pretrained(str(resume_dir))

    model_vocab_size = max(vocab_size, config.MODEL_MIN_VOCAB_SIZE)
    llama_config = LlamaConfig(
        vocab_size=model_vocab_size,
        hidden_size=config.HIDDEN_SIZE,
        intermediate_size=config.INTERMEDIATE_SIZE,
        num_hidden_layers=config.NUM_HIDDEN_LAYERS,
        num_attention_heads=config.NUM_ATTENTION_HEADS,
        num_key_value_heads=config.NUM_KEY_VALUE_HEADS,
        max_position_embeddings=config.MAX_POSITION_EMBEDDINGS,
        rms_norm_eps=config.RMS_NORM_EPS,
        pad_token_id=pad_token_id,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        tie_word_embeddings=False,
        **config.get_llama_rope_kwargs(),
    )
    return LlamaForCausalLM(llama_config)


def save_checkpoint(
    checkpoint_dir: Path,
    model: LlamaForCausalLM,
    tokenizer: miditok.REMI,
    epoch: int,
    global_step: int,
    train_loss: float,
    val_loss: float,
) -> None:
    """Persist model weights, REMI+ tokenizer JSON, and metadata."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(checkpoint_dir))
    tokenizer.save(checkpoint_dir / config.TOKENIZER_PATH.name)

    meta = {
        "epoch": epoch,
        "global_step": global_step,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "active_vocab_size": len(tokenizer),
        "model_vocab_size": int(model.config.vocab_size),
        "special_tokens": config.get_special_token_ids(tokenizer),
    }
    with (checkpoint_dir / "tokenizer_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


@torch.no_grad()
def evaluate(
    model: LlamaForCausalLM,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> float:
    """Compute average validation loss across all validation batches."""
    model.eval()
    total_loss = 0.0
    total_batches = 0
    use_amp = device.type == "cuda" and amp_dtype in {torch.float16, torch.bfloat16}

    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        ctx = (
            torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
            if use_amp
            else nullcontext()
        )
        with ctx:
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
        total_loss += float(outputs.loss.item())
        total_batches += 1

    return total_loss / max(1, total_batches)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for training."""
    parser = argparse.ArgumentParser(
        description="Train LlamaForCausalLM on multitrack REMI+ BPE MIDI sequences."
    )
    parser.add_argument("--dataset_path", type=Path, default=config.DATASET_PATH)
    parser.add_argument("--tokenizer_path", type=Path, default=config.TOKENIZER_PATH)
    parser.add_argument("--checkpoints_dir", type=Path, default=config.CHECKPOINTS_DIR)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--grad_accum_steps", type=int, default=config.GRAD_ACCUM_STEPS)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--weight_decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--warmup_ratio", type=float, default=config.WARMUP_RATIO)
    parser.add_argument(
        "--max_steps",
        type=int,
        default=0,
        help="Optional cap on optimizer steps (0 = full epochs).",
    )
    parser.add_argument("--val_split", type=float, default=config.VAL_SPLIT)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional checkpoint directory to resume weights from.",
    )
    return parser.parse_args()


def main() -> None:
    """Run training and validation loop with mixed precision and cosine scheduling."""
    args = parse_args()
    set_seed(args.seed)
    config.ensure_directories()

    if not args.dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at '{args.dataset_path}'. Run 1_prepare_dataset.py first."
        )
    if not args.tokenizer_path.is_file():
        raise FileNotFoundError(
            f"Tokenizer not found at '{args.tokenizer_path}'. Run 1_prepare_dataset.py first."
        )

    device, amp_dtype, use_grad_scaler = detect_device_and_precision()
    use_amp = device.type == "cuda" and amp_dtype in {torch.float16, torch.bfloat16}
    print(
        f"Using device={device}, dtype={amp_dtype}, "
        f"amp={'enabled' if use_amp else 'disabled'}, "
        f"grad_scaler={'enabled' if use_grad_scaler else 'disabled'}"
    )

    tokenizer = miditok.REMI(params=args.tokenizer_path)
    dataset_payload = torch.load(args.dataset_path, weights_only=True)
    sequences: list[torch.Tensor] = dataset_payload["sequences"]
    special_ids = config.get_special_token_ids(tokenizer)
    pad_token_id = int(dataset_payload.get("pad_token_id", special_ids["pad_token_id"]))
    bos_token_id = int(dataset_payload.get("bos_token_id", special_ids["bos_token_id"]))
    eos_token_id = int(dataset_payload.get("eos_token_id", special_ids["eos_token_id"]))

    train_seqs, val_seqs = split_train_val(sequences, args.val_split, args.seed)
    train_dataset = MidiSequenceDataset(train_seqs, max_len=config.MAX_POSITION_EMBEDDINGS)
    val_dataset = MidiSequenceDataset(val_seqs, max_len=config.MAX_POSITION_EMBEDDINGS)

    collate_fn = make_collate_fn(
        pad_token_id=pad_token_id,
        max_len=config.MAX_POSITION_EMBEDDINGS,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    model = build_model(
        vocab_size=len(tokenizer),
        pad_token_id=pad_token_id,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        resume_dir=args.resume,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Initialized LlamaForCausalLM: total_params={total_params:,} "
        f"({total_params / 1e6:.2f}M), trainable={trainable_params:,}, "
        f"active_vocab={len(tokenizer)}, model_vocab={model.config.vocab_size}"
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, args.grad_accum_steps)))
    total_optim_steps = args.epochs * steps_per_epoch
    if args.max_steps > 0:
        total_optim_steps = min(total_optim_steps, args.max_steps)
    warmup_steps = int(total_optim_steps * args.warmup_ratio)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max(1, total_optim_steps),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    best_val_loss = float("inf")
    global_step = 0
    best_dir = args.checkpoints_dir / "best_model"
    latest_dir = args.checkpoints_dir / "latest_model"

    print(
        f"Starting training: epochs={args.epochs}, train_chunks={len(train_dataset)}, "
        f"val_chunks={len(val_dataset)}, total_optim_steps={total_optim_steps}"
    )

    stop_training = False
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        micro_steps = 0

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for step_idx, batch in enumerate(progress, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            ctx = (
                torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
                if use_amp
                else nullcontext()
            )
            with ctx:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                raw_loss = outputs.loss
                scaled_loss = raw_loss / max(1, args.grad_accum_steps)

            if use_grad_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            epoch_loss += float(raw_loss.item())
            micro_steps += 1

            is_accum_boundary = (step_idx % max(1, args.grad_accum_steps) == 0) or (
                step_idx == len(train_loader)
            )
            if is_accum_boundary:
                if use_grad_scaler:
                    scaler.unscale_(optimizer)
                    clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
                    optimizer.step()

                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                current_lr = scheduler.get_last_lr()[0]
                progress.set_postfix(
                    loss=f"{raw_loss.item():.4f}",
                    lr=f"{current_lr:.2e}",
                    step=global_step,
                )

                if args.max_steps > 0 and global_step >= args.max_steps:
                    stop_training = True
                    break

        train_loss = epoch_loss / max(1, micro_steps)
        val_loss = evaluate(model, val_loader, device, amp_dtype)
        print(
            f"Epoch {epoch}/{args.epochs} | step={global_step} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f}"
        )

        save_checkpoint(
            checkpoint_dir=latest_dir,
            model=model,
            tokenizer=tokenizer,
            epoch=epoch,
            global_step=global_step,
            train_loss=train_loss,
            val_loss=val_loss,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                checkpoint_dir=best_dir,
                model=model,
                tokenizer=tokenizer,
                epoch=epoch,
                global_step=global_step,
                train_loss=train_loss,
                val_loss=val_loss,
            )
            print(f"  -> New best checkpoint saved to {best_dir} (val_loss={val_loss:.4f})")

        if stop_training:
            print(f"Reached --max_steps={args.max_steps}; stopping early.")
            break

    print(f"Training complete. Best val_loss={best_val_loss:.4f}")


if __name__ == "__main__":
    main()
