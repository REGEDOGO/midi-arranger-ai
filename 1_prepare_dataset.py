"""Prepare multitrack MIDI dataset, train REMI+ BPE tokenizer, and save sequences."""

from __future__ import annotations

import argparse
from pathlib import Path

import miditok
import symusic
import torch
from tqdm import tqdm

import config


def find_midi_files(raw_dir: Path) -> list[Path]:
    """Recursively collect .mid and .midi files sorted deterministically."""
    midi_files: list[Path] = []
    for path in raw_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".mid", ".midi"}:
            midi_files.append(path)
    return sorted(midi_files)


def estimate_num_bars(score: symusic.Score) -> float:
    """Estimate the number of bars in a symusic Score accounting for time signatures."""
    tpq = getattr(score, "tpq", 0)
    if tpq <= 0:
        return 0.0

    end_tick = max((note.end for track in score.tracks for note in track.notes), default=0)
    if end_tick <= 0:
        end_tick = int(score.end())
    if end_tick <= 0:
        return 0.0

    time_sigs = sorted(score.time_signatures, key=lambda ts: ts.time)
    if not time_sigs:
        ticks_per_bar = tpq * 4.0
        return end_tick / ticks_per_bar

    total_bars = 0.0
    prev_tick = 0
    curr_num, curr_den = 4, 4

    for ts in time_sigs:
        ts_tick = max(0, int(ts.time))
        if ts_tick >= end_tick:
            break
        if ts_tick > prev_tick:
            ticks_per_bar = tpq * 4.0 * (curr_num / curr_den)
            if ticks_per_bar > 0:
                total_bars += (ts_tick - prev_tick) / ticks_per_bar
            prev_tick = ts_tick
        if ts.numerator > 0 and ts.denominator > 0:
            curr_num, curr_den = int(ts.numerator), int(ts.denominator)

    ticks_per_bar = tpq * 4.0 * (curr_num / curr_den)
    if ticks_per_bar > 0 and end_tick > prev_tick:
        total_bars += (end_tick - prev_tick) / ticks_per_bar

    return total_bars


def count_bars_and_validate(
    midi_path: Path,
    min_bars: int = config.MIN_BARS,
    min_notes: int = config.MIN_NOTES,
) -> tuple[bool, float, int, str]:
    """Validate a MIDI file against corruption, emptiness, and minimum bar count."""
    try:
        score = symusic.Score(str(midi_path))
    except Exception as exc:
        return False, 0.0, 0, f"corrupted/unreadable ({exc})"

    if getattr(score, "tpq", 0) <= 0:
        return False, 0.0, 0, f"invalid TPQ ({getattr(score, 'tpq', 0)})"

    if len(score.tracks) == 0:
        return False, 0.0, 0, "no tracks"

    total_notes = sum(len(track.notes) for track in score.tracks)
    if total_notes < min_notes:
        return False, 0.0, total_notes, f"too few notes ({total_notes} < {min_notes})"

    num_bars = estimate_num_bars(score)
    if num_bars < min_bars:
        return False, num_bars, total_notes, f"too short ({num_bars:.2f} < {min_bars} bars)"

    return True, num_bars, total_notes, "ok"


def chunk_token_ids(
    ids: list[int],
    bos_id: int,
    eos_id: int,
    max_seq_len: int,
    stride: int,
    min_seq_len: int = config.MIN_SEQ_LEN,
) -> list[torch.Tensor]:
    """Wrap sequence with BOS/EOS and split into overlapping training chunks."""
    if not ids:
        return []

    framed = [bos_id] + ids + [eos_id]
    if len(framed) < 4:
        return []

    if len(framed) <= max_seq_len:
        return [torch.tensor(framed, dtype=torch.long)]

    chunks: list[torch.Tensor] = []
    start = 0
    while start < len(framed):
        end = min(start + max_seq_len, len(framed))
        window = framed[start:end]
        if len(window) >= min_seq_len:
            chunks.append(torch.tensor(window, dtype=torch.long))
        if end == len(framed):
            break
        start += stride

    return chunks


def extract_ids_from_encoded(encoded: miditok.TokSequence | list[miditok.TokSequence]) -> list[int]:
    """Extract integer token IDs from MidiTok encode output safely."""
    if isinstance(encoded, list):
        ids: list[int] = []
        for seq in encoded:
            ids.extend(int(x) for x in seq.ids)
        return ids
    return [int(x) for x in encoded.ids]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset preparation."""
    parser = argparse.ArgumentParser(
        description="Validate MIDI files, train REMI+ BPE tokenizer, and prepare dataset."
    )
    parser.add_argument(
        "--raw_dir",
        type=Path,
        default=config.RAW_MIDI_DIR,
        help="Directory containing raw .mid/.midi files.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=config.PROCESSED_DIR,
        help="Directory to save tokenizer.json and dataset.pt.",
    )
    parser.add_argument(
        "--vocab_size",
        type=int,
        default=config.BPE_VOCAB_SIZE,
        help="Target vocabulary size for BPE training.",
    )
    parser.add_argument(
        "--min_bars",
        type=int,
        default=config.MIN_BARS,
        help="Minimum number of bars required to keep a MIDI file.",
    )
    parser.add_argument(
        "--min_notes",
        type=int,
        default=config.MIN_NOTES,
        help="Minimum total notes required to keep a MIDI file.",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=config.MAX_SEQ_LEN,
        help="Maximum sequence length for model context windows.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=config.SEQ_STRIDE,
        help="Sliding window stride when chunking long token sequences.",
    )
    return parser.parse_args()


def main() -> None:
    """Run MIDI dataset validation, BPE tokenizer training, and sequence export."""
    args = parse_args()
    config.ensure_directories()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw_files = find_midi_files(args.raw_dir)
    if not raw_files:
        raise FileNotFoundError(
            f"No .mid/.midi files found in '{args.raw_dir}'. "
            "Add multitrack MIDI files before running 1_prepare_dataset.py."
        )

    print(f"Scanning {len(raw_files)} MIDI file(s) in {args.raw_dir}...")
    valid_files: list[Path] = []
    rejected_reasons: list[tuple[Path, str]] = []

    for midi_path in tqdm(raw_files, desc="Validating MIDI files"):
        is_valid, num_bars, total_notes, reason = count_bars_and_validate(
            midi_path, min_bars=args.min_bars, min_notes=args.min_notes
        )
        if is_valid:
            valid_files.append(midi_path)
        else:
            rejected_reasons.append((midi_path, reason))

    print(
        f"Validation complete: {len(valid_files)} valid, "
        f"{len(rejected_reasons)} rejected (out of {len(raw_files)})."
    )
    if rejected_reasons:
        for bad_path, reason in rejected_reasons[:10]:
            print(f"  [REJECTED] {bad_path.name}: {reason}")
        if len(rejected_reasons) > 10:
            print(f"  ... and {len(rejected_reasons) - 10} more rejected files.")

    if not valid_files:
        raise RuntimeError("No valid MIDI files remained after filtering.")

    # Initialize REMI+ tokenizer (multitrack, single stream, chords, tempos, time sigs, drums -1)
    tokenizer_config = config.create_tokenizer_config()
    tokenizer = miditok.REMI(tokenizer_config=tokenizer_config)
    base_vocab_size = len(tokenizer)

    print(
        f"Training BPE on {len(valid_files)} valid files "
        f"(base vocab={base_vocab_size}, target vocab={args.vocab_size})..."
    )
    tokenizer.train(
        vocab_size=args.vocab_size,
        model="BPE",
        files_paths=valid_files,
    )

    tokenizer_out = args.output_dir / config.TOKENIZER_PATH.name
    tokenizer.save(tokenizer_out)
    print(f"Saved trained REMI+ BPE tokenizer (vocab={len(tokenizer)}) to {tokenizer_out}")

    special_ids = config.get_special_token_ids(tokenizer)
    pad_id = special_ids["pad_token_id"]
    bos_id = special_ids["bos_token_id"]
    eos_id = special_ids["eos_token_id"]

    sequences: list[torch.Tensor] = []
    encoding_errors = 0

    for midi_path in tqdm(valid_files, desc="Tokenizing MIDI files"):
        try:
            encoded = tokenizer.encode(midi_path)
            ids = extract_ids_from_encoded(encoded)
            chunks = chunk_token_ids(
                ids=ids,
                bos_id=bos_id,
                eos_id=eos_id,
                max_seq_len=args.max_seq_len,
                stride=args.stride,
            )
            sequences.extend(chunks)
        except Exception as exc:
            encoding_errors += 1
            print(f"  [SKIPPED ENCODE] {midi_path.name}: {exc}")

    if not sequences:
        raise RuntimeError("Tokenization produced zero valid training sequences.")

    dataset_payload = {
        "sequences": sequences,
        "vocab_size": len(tokenizer),
        "pad_token_id": pad_id,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "num_files_total": len(raw_files),
        "num_files_valid": len(valid_files) - encoding_errors,
        "num_files_rejected": len(rejected_reasons) + encoding_errors,
    }
    dataset_out = args.output_dir / config.DATASET_PATH.name
    torch.save(dataset_payload, dataset_out)

    total_tokens = sum(len(seq) for seq in sequences)
    print(
        f"Saved {len(sequences)} sequence chunks ({total_tokens:,} tokens) "
        f"to {dataset_out}"
    )


if __name__ == "__main__":
    main()
