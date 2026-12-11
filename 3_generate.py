"""Generate multitrack MIDI arrangements ready for FL Studio."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import miditok
import numpy as np
import symusic
import torch
from transformers import (
    LlamaForCausalLM,
    LogitsProcessor,
    LogitsProcessorList,
    StoppingCriteria,
    StoppingCriteriaList,
)

import config


class ValidVocabLogitsProcessor(LogitsProcessor):
    """Restrict generation logits to active MidiTok tokens and mask forbidden IDs."""

    def __init__(self, active_vocab_size: int, forbidden_ids: set[int]) -> None:
        self.active_vocab_size = active_vocab_size
        self.forbidden_ids = sorted(
            idx for idx in forbidden_ids if 0 <= idx < active_vocab_size
        )

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if self.active_vocab_size < scores.shape[-1]:
            scores[:, self.active_vocab_size :] = -float("inf")
        if self.forbidden_ids:
            scores[:, self.forbidden_ids] = -float("inf")
        return scores


class BarCountStoppingCriteria(StoppingCriteria):
    """Stop autoregressive generation once the requested number of bars is reached."""

    def __init__(
        self,
        prompt_length: int,
        target_bars: int,
        bar_info_by_id: dict[int, tuple[int, bool]],
    ) -> None:
        self.prompt_length = prompt_length
        self.target_bars = max(1, target_bars)
        self.bar_info_by_id = bar_info_by_id

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any
    ) -> bool:
        generated_ids = input_ids[0, self.prompt_length :].tolist()
        if not generated_ids:
            return False
        bars_generated = sum(self.bar_info_by_id.get(int(tid), (0, False))[0] for tid in generated_ids)
        if bars_generated > self.target_bars:
            return True
        if bars_generated == self.target_bars:
            last_bars, last_has_notes = self.bar_info_by_id.get(int(generated_ids[-1]), (0, False))
            if last_bars > 0 and last_has_notes:
                return True
        return False


def build_bar_count_lookup(tokenizer: miditok.REMI) -> dict[int, tuple[int, bool]]:
    """Precompute (bar_count, contains_notes) for each token ID."""
    lookup: dict[int, tuple[int, bool]] = {}
    vocab_size = len(tokenizer)

    for tid in range(vocab_size):
        if tokenizer.is_trained and hasattr(tokenizer, "_model") and tokenizer._model is not None:
            byte_str = tokenizer._model.id_to_token(tid)
            base_tokens = tokenizer._vocab_learned_bytes_to_tokens.get(byte_str, [])
        else:
            try:
                base_tokens = [str(tokenizer[tid])]
            except Exception:
                base_tokens = []
        bar_count = sum(1 for tok in base_tokens if tok.startswith("Bar_"))
        has_notes = any(
            tok.startswith(("Pitch_", "PitchDrum_")) for tok in base_tokens
        )
        lookup[tid] = (bar_count, has_notes)

    return lookup


def detect_inference_device() -> torch.device:
    """Select the fastest available inference device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_generation_seed(seed: int | None) -> None:
    """Set random seeds when deterministic generation is requested."""
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _extract_ids(encoded: miditok.TokSequence | list[miditok.TokSequence]) -> list[int]:
    if isinstance(encoded, list):
        out: list[int] = []
        for seq in encoded:
            out.extend(int(x) for x in seq.ids)
        return out
    return [int(x) for x in encoded.ids]


def resolve_checkpoint_and_tokenizer(
    checkpoint_dir: Path,
    tokenizer_path: Path | None = None,
    allow_untrained_fallback: bool = True,
) -> tuple[Path | None, Path | None]:
    """Locate valid model checkpoint directory and tokenizer JSON."""
    ckpt: Path | None = Path(checkpoint_dir)
    if not ckpt.exists() or not (ckpt / "config.json").is_file():
        fallback = config.LATEST_MODEL_DIR
        if fallback.exists() and (fallback / "config.json").is_file():
            ckpt = fallback
        elif allow_untrained_fallback:
            ckpt = None
        else:
            raise FileNotFoundError(
                f"No trained checkpoint found at '{checkpoint_dir}' or '{fallback}'. "
                "Run 2_train.py first."
            )

    tok_path: Path | None = None
    if tokenizer_path is not None and Path(tokenizer_path).is_file():
        tok_path = Path(tokenizer_path)
    elif ckpt is not None and (ckpt / config.TOKENIZER_PATH.name).is_file():
        tok_path = ckpt / config.TOKENIZER_PATH.name
    elif config.TOKENIZER_PATH.is_file():
        tok_path = config.TOKENIZER_PATH
    elif not allow_untrained_fallback:
        raise FileNotFoundError(
            "Could not locate tokenizer.json in checkpoint directory or data/processed/."
        )

    return ckpt, tok_path


def _track_sort_key(track: symusic.Track) -> tuple[int, int, str]:
    """Order tracks cleanly for FL Studio Channel Rack: Drums -> Bass -> Chords -> Melody."""
    if track.is_drum:
        return (0, 0, track.name)
    prog = int(track.program)
    if 32 <= prog <= 39:  # Basses
        return (1, prog, track.name)
    if prog in set(range(0, 32)) | set(range(40, 56)) | set(range(88, 96)):  # Keys/Guitars/Strings/Pads
        return (2, prog, track.name)
    return (3, prog, track.name)


_KEY_TO_SEMITONE = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4,
    "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9,
    "A#": 10, "Bb": 10, "B": 11,
}

_SCALE_INTERVALS = {
    "Minor": [0, 2, 3, 5, 7, 8, 10],
    "Major": [0, 2, 4, 5, 7, 9, 11],
    "Dorian": [0, 2, 3, 5, 7, 9, 10],
    "Phrygian": [0, 1, 3, 5, 7, 8, 10],
    "Harmonic Minor": [0, 2, 3, 5, 7, 8, 11],
    "Pentatonic Minor": [0, 3, 5, 7, 10, 12, 15],
}

_MOOD_PROGRESSIONS = {
    "Dark Trap": [0, 5, 4, 5],
    "Lo-Fi": [1, 4, 0, 5],
    "Pop": [0, 4, 5, 3],
    "Cinematic": [0, 5, 2, 6],
    "Synthwave": [0, 5, 3, 4],
}


def _add_fallback_arrangement_layers(
    score: symusic.Score,
    target_bars: int,
    root_key: str = "C",
    scale_name: str = "Minor",
    mood: str = "Dark Trap",
    seed: int | None = None,
) -> list[str]:
    """Ensure core multitrack layers exist when decoding from an untrained/undertrained model."""
    rng = random.Random(seed)
    tpq = max(1, int(score.tpq))
    ticks_per_bar = tpq * 4
    total_ticks = max(1, target_bars) * ticks_per_bar
    added_roles: list[str] = []

    has_drums = any(t.is_drum and len(t.notes) > 0 for t in score.tracks)
    has_bass = any((not t.is_drum) and 32 <= t.program <= 39 and len(t.notes) > 0 for t in score.tracks)
    has_chords = any(
        (not t.is_drum) and (0 <= t.program <= 31 or 48 <= t.program <= 55 or 88 <= t.program <= 95) and len(t.notes) > 0
        for t in score.tracks
    )
    has_melody = any(
        (not t.is_drum) and (56 <= t.program <= 87 or t.program >= 96) and len(t.notes) > 0
        for t in score.tracks
    )

    non_empty_tracks = [t for t in score.tracks if len(t.notes) > 0]
    total_notes = sum(len(t.notes) for t in non_empty_tracks)
    if len(non_empty_tracks) >= 3 and total_notes >= target_bars * 4:
        return added_roles

    root_semitone = _KEY_TO_SEMITONE.get(root_key, 0)
    scale = _SCALE_INTERVALS.get(scale_name, _SCALE_INTERVALS["Minor"])
    degrees = _MOOD_PROGRESSIONS.get(mood, _MOOD_PROGRESSIONS["Dark Trap"])
    base_octave_midi = 48 + root_semitone  # C3..B3

    def _chord_for_bar(bar_idx: int) -> tuple[int, tuple[int, ...]]:
        deg = degrees[bar_idx % len(degrees)] % len(scale)
        chord_root = base_octave_midi + scale[deg]
        third = scale[(deg + 2) % len(scale)] - scale[deg]
        fifth = scale[(deg + 4) % len(scale)] - scale[deg]
        if third <= 0:
            third += 12
        if fifth <= 0:
            fifth += 12
        if mood in {"Lo-Fi", "Cinematic"}:
            seventh = scale[(deg + 6) % len(scale)] - scale[deg]
            if seventh <= 0:
                seventh += 12
            return chord_root, (0, third, fifth, seventh)
        return chord_root, (0, third, fifth)

    if not has_drums:
        drum_track = symusic.Track(program=0, is_drum=True, name=config.get_gm_track_name(-1, True))
        sixteenth = max(1, tpq // 4)
        for bar in range(target_bars):
            bar_start = bar * ticks_per_bar
            for step16 in range(16):
                tick = bar_start + step16 * sixteenth
                if tick >= total_ticks:
                    break
                # Hi-hats (with Trap/Drill 32nd/16th rolls on beats 3-4)
                if mood == "Dark Trap":
                    if step16 % 2 == 0 or (bar % 2 == 1 and step16 in {11, 13, 15}):
                        drum_track.notes.append(symusic.Note(tick, sixteenth, 42, rng.randint(68, 92)))
                    if step16 in {0, 6, 10}:
                        drum_track.notes.append(symusic.Note(tick, sixteenth * 2, 36, rng.randint(105, 120)))
                    if step16 in {4, 12}:
                        drum_track.notes.append(symusic.Note(tick, sixteenth * 2, 38, rng.randint(96, 114)))
                else:
                    if step16 % 2 == 0:
                        hat = 46 if (step16 == 14 and bar % 2 == 1) else 42
                        drum_track.notes.append(symusic.Note(tick, sixteenth, hat, rng.randint(65, 88)))
                    if step16 in {0, 8} or (step16 == 10 and bar % 2 == 1):
                        drum_track.notes.append(symusic.Note(tick, sixteenth * 2, 36, rng.randint(98, 114)))
                    if step16 in {4, 12}:
                        drum_track.notes.append(symusic.Note(tick, sixteenth * 2, 38, rng.randint(88, 108)))
        score.tracks.append(drum_track)
        added_roles.append("Drums")

    if not has_bass:
        bass_prog = 38 if mood in {"Dark Trap", "Synthwave"} else 33
        bass_track = symusic.Track(
            program=bass_prog,
            is_drum=False,
            name=config.get_gm_track_name(bass_prog, False),
        )
        for bar in range(target_bars):
            chord_root, _ = _chord_for_bar(bar)
            bass_root = chord_root - 12
            bar_start = bar * ticks_per_bar
            if mood == "Dark Trap":
                offsets = [(0, tpq * 1.5, 0), (tpq * 1.5, tpq, 0), (tpq * 2.5, tpq * 1.25, 7)]
                for beat_off, dur, semi in offsets:
                    tick = int(bar_start + beat_off)
                    bass_track.notes.append(symusic.Note(tick, max(1, int(dur)), bass_root + semi, 104))
            else:
                for beat in range(4):
                    tick = bar_start + beat * tpq
                    pitch = bass_root if beat != 2 else bass_root + 7
                    bass_track.notes.append(symusic.Note(tick, max(1, int(tpq * 0.85)), pitch, 92))
        score.tracks.append(bass_track)
        added_roles.append("Bass")

    if not has_chords:
        chord_prog = 4 if mood == "Lo-Fi" else (89 if mood in {"Cinematic", "Synthwave"} else 0)
        chord_track = symusic.Track(
            program=chord_prog,
            is_drum=False,
            name=config.get_gm_track_name(chord_prog, False),
        )
        for bar in range(target_bars):
            chord_root, intervals = _chord_for_bar(bar)
            bar_start = bar * ticks_per_bar
            for interval in intervals:
                chord_track.notes.append(
                    symusic.Note(bar_start, max(1, ticks_per_bar - tpq // 4), chord_root + interval, 78)
                )
        score.tracks.append(chord_track)
        added_roles.append("Chords")

    if not has_melody:
        lead_prog = 80 if mood in {"Dark Trap", "Synthwave"} else (73 if mood == "Lo-Fi" else 81)
        lead_track = symusic.Track(
            program=lead_prog,
            is_drum=False,
            name=config.get_gm_track_name(lead_prog, False),
        )
        eighth = max(1, tpq // 2)
        for bar in range(target_bars):
            bar_start = bar * ticks_per_bar
            motif = [0, 2, 4, 2, 5, 4, 2, 0] if bar % 2 == 0 else [4, 5, 4, 2, 1, 2, 0, 4]
            for idx, deg in enumerate(motif):
                if rng.random() < 0.15 and idx not in {0, 4}:
                    continue
                tick = bar_start + idx * eighth
                pitch = base_octave_midi + 24 + scale[deg % len(scale)]
                lead_track.notes.append(
                    symusic.Note(tick, max(1, int(eighth * 0.85)), pitch, rng.randint(84, 108))
                )
        score.tracks.append(lead_track)
        added_roles.append("Melody")

    return added_roles


def export_fl_studio_midi(
    score: symusic.Score,
    output_path: Path,
    target_bars: int,
    bpm: float | None = None,
    root_key: str = "C",
    scale_name: str = "Minor",
    mood: str = "Dark Trap",
    seed: int | None = None,
) -> tuple[symusic.Score, list[str]]:
    """Clean tracks, split instruments by GM program & Channel 10 drums, and write .mid."""
    clean_score = symusic.Score(max(1, int(score.tpq or 480)))

    # Preserve or set default tempo and 4/4 time signature at tick 0
    if len(score.tempos) > 0 and bpm is None:
        for t in sorted(score.tempos, key=lambda x: x.time):
            qpm = float(max(30.0, min(260.0, t.qpm)))
            clean_score.tempos.append(symusic.Tempo(max(0, int(t.time)), qpm))
    if len(clean_score.tempos) == 0 or clean_score.tempos[0].time != 0:
        default_qpm = float(bpm) if bpm is not None else (
            clean_score.tempos[0].qpm if len(clean_score.tempos) > 0 else 120.0
        )
        clean_score.tempos.insert(0, symusic.Tempo(0, max(40.0, min(250.0, default_qpm))))

    if len(score.time_signatures) > 0:
        for ts in sorted(score.time_signatures, key=lambda x: x.time):
            if ts.numerator > 0 and ts.denominator > 0:
                clean_score.time_signatures.append(
                    symusic.TimeSignature(max(0, int(ts.time)), int(ts.numerator), int(ts.denominator))
                )
    if len(clean_score.time_signatures) == 0 or clean_score.time_signatures[0].time != 0:
        clean_score.time_signatures.insert(0, symusic.TimeSignature(0, 4, 4))

    # Group tracks cleanly by (is_drum, program) so FL Studio Channel Rack gets one channel per instrument
    grouped: dict[tuple[bool, int], symusic.Track] = {}
    for track in score.tracks:
        is_drum = bool(track.is_drum)
        program = 0 if is_drum else max(0, min(127, int(track.program)))
        key = (is_drum, program)
        if key not in grouped:
            grouped[key] = symusic.Track(
                program=program,
                is_drum=is_drum,
                name=config.get_gm_track_name(program, is_drum=is_drum),
            )

        seen_notes: set[tuple[int, int]] = set()
        for note in track.notes:
            start = max(0, int(note.time))
            duration = max(1, int(note.duration))
            pitch = max(0, min(127, int(note.pitch)))
            velocity = max(1, min(127, int(note.velocity)))
            if (start, pitch) in seen_notes:
                continue
            seen_notes.add((start, pitch))
            grouped[key].notes.append(symusic.Note(start, duration, pitch, velocity))

    for track in grouped.values():
        if len(track.notes) > 0:
            track.notes.sort(key=lambda n: (n.time, n.pitch))
            clean_score.tracks.append(track)

    added_roles = _add_fallback_arrangement_layers(
        clean_score,
        target_bars=target_bars,
        root_key=root_key,
        scale_name=scale_name,
        mood=mood,
        seed=seed,
    )
    clean_score.tracks.sort(key=_track_sort_key)

    for track in clean_score.tracks:
        track.notes.sort(key=lambda n: (n.time, n.pitch))

    if clean_score.tpq != 480:
        clean_score = clean_score.resample(tpq=480)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean_score.dump_midi(str(output_path))
    return clean_score, added_roles


def generate_arrangement(
    bars: int = config.DEFAULT_BARS,
    temperature: float = config.DEFAULT_TEMPERATURE,
    top_p: float = config.DEFAULT_TOP_P,
    top_k: int = config.DEFAULT_TOP_K,
    repetition_penalty: float = config.DEFAULT_REPETITION_PENALTY,
    seed_midi: Path | str | None = None,
    output_path: Path | str = config.OUTPUTS_DIR / "generated_arrangement.mid",
    checkpoint_dir: Path | str = config.BEST_MODEL_DIR,
    max_new_tokens: int = config.DEFAULT_MAX_NEW_TOKENS,
    seed: int | None = None,
    allow_untrained_fallback: bool = True,
    bpm: float | None = None,
    root_key: str = "C",
    scale_name: str = "Minor",
    mood: str = "Dark Trap",
) -> tuple[Path, dict[str, Any]]:
    """Generate a multitrack MIDI arrangement from scratch or from a seed MIDI."""
    set_generation_seed(seed)
    ckpt_dir, tok_path = resolve_checkpoint_and_tokenizer(
        Path(checkpoint_dir),
        allow_untrained_fallback=allow_untrained_fallback,
    )
    device = detect_inference_device()

    seed_score: symusic.Score | None = None
    if seed_midi is not None and str(seed_midi).strip() != "":
        seed_path = Path(seed_midi)
        if not seed_path.is_file():
            raise FileNotFoundError(f"Seed MIDI file not found: '{seed_path}'")
        seed_score = symusic.Score(str(seed_path))

    mode = "continuation" if seed_score is not None else "from_scratch"
    prompt_len = 1
    generated_only_len = 0
    clean_tokens_len = 0

    if ckpt_dir is not None and tok_path is not None:
        tokenizer = miditok.REMI(params=tok_path)
        model = LlamaForCausalLM.from_pretrained(str(ckpt_dir))
        model.to(device)
        model.eval()

        special_ids = config.get_special_token_ids(tokenizer)
        pad_id = special_ids["pad_token_id"]
        bos_id = special_ids["bos_token_id"]
        eos_id = special_ids["eos_token_id"]
        mask_id = special_ids["mask_token_id"]
        active_vocab_size = len(tokenizer)

        prompt_ids: list[int] = [bos_id]
        if seed_score is not None:
            encoded_seed = tokenizer.encode(seed_score)
            seed_ids = [
                tid for tid in _extract_ids(encoded_seed)
                if tid not in {pad_id, bos_id, eos_id, mask_id} and 0 <= tid < active_vocab_size
            ]
            max_prompt_tokens = max(32, int(model.config.max_position_embeddings) - max_new_tokens)
            if len(seed_ids) > max_prompt_tokens - 1:
                seed_ids = seed_ids[-(max_prompt_tokens - 1) :]
            prompt_ids = [bos_id] + seed_ids

        prompt_len = len(prompt_ids)
        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_tensor, dtype=torch.long)

        logits_processors = LogitsProcessorList(
            [
                ValidVocabLogitsProcessor(
                    active_vocab_size=active_vocab_size,
                    forbidden_ids={pad_id, bos_id, mask_id},
                )
            ]
        )
        bar_lookup = build_bar_count_lookup(tokenizer)
        stopping_criteria = StoppingCriteriaList(
            [
                BarCountStoppingCriteria(
                    prompt_length=len(prompt_ids),
                    target_bars=bars,
                    bar_info_by_id=bar_lookup,
                )
            ]
        )

        available_ctx = max(64, int(model.config.max_position_embeddings) - len(prompt_ids))
        effective_max_new = min(max_new_tokens, available_ctx)

        do_sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_tensor,
            "attention_mask": attention_mask,
            "max_new_tokens": effective_max_new,
            "min_new_tokens": min(16, effective_max_new),
            "do_sample": do_sample,
            "repetition_penalty": repetition_penalty,
            "pad_token_id": pad_id,
            "eos_token_id": eos_id,
            "logits_processor": logits_processors,
            "stopping_criteria": stopping_criteria,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)
            gen_kwargs["top_k"] = int(top_k)

        with torch.no_grad():
            output_ids = model.generate(**gen_kwargs)[0].tolist()

        generated_only = output_ids[len(prompt_ids) :]
        generated_only_len = len(generated_only)
        clean_tokens = [
            int(tid)
            for tid in output_ids
            if tid not in {pad_id, bos_id, eos_id, mask_id} and 0 <= tid < active_vocab_size
        ]
        clean_tokens_len = len(clean_tokens)

        if clean_tokens:
            try:
                tok_seq = miditok.TokSequence(
                    ids=clean_tokens,
                    are_ids_encoded=tokenizer.is_trained,
                )
                decoded_score = tokenizer.decode(tok_seq)
            except Exception as exc:
                print(f"[WARN] Token decoding fallback triggered ({exc}); creating score shell.")
                decoded_score = symusic.Score(480)
        else:
            decoded_score = symusic.Score(480)

        if seed_score is not None and sum(len(t.notes) for t in decoded_score.tracks) == 0:
            decoded_score = seed_score.copy()
        checkpoint_label = str(ckpt_dir)
    else:
        print(
            "[WARN] No trained checkpoint found; generating multitrack arrangement "
            "with untrained fallback synthesizer shell."
        )
        decoded_score = seed_score.copy() if seed_score is not None else symusic.Score(480)
        checkpoint_label = "untrained_fallback"

    out_file = Path(output_path)
    final_score, fallback_roles = export_fl_studio_midi(
        score=decoded_score,
        output_path=out_file,
        target_bars=bars,
        bpm=bpm,
        root_key=root_key,
        scale_name=scale_name,
        mood=mood,
        seed=seed,
    )

    track_summary = [
        {
            "name": track.name,
            "program": -1 if track.is_drum else int(track.program),
            "is_drum": bool(track.is_drum),
            "channel": 10 if track.is_drum else (idx + 1 if idx < 9 else idx + 2),
            "notes": len(track.notes),
        }
        for idx, track in enumerate(final_score.tracks)
    ]

    metadata = {
        "mode": mode,
        "output_path": str(out_file),
        "checkpoint": checkpoint_label,
        "device": str(device),
        "prompt_tokens": prompt_len,
        "generated_tokens": generated_only_len,
        "decoded_music_tokens": clean_tokens_len,
        "fallback_enriched_roles": fallback_roles,
        "bpm": float(final_score.tempos[0].qpm) if len(final_score.tempos) > 0 else float(bpm or 120.0),
        "num_tracks": len(final_score.tracks),
        "total_notes": sum(len(t.notes) for t in final_score.tracks),
        "tracks": track_summary,
    }
    return out_file, metadata


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for arrangement generation."""
    parser = argparse.ArgumentParser(
        description="Generate multitrack MIDI arrangement ready for FL Studio."
    )
    parser.add_argument("--bars", type=int, default=config.DEFAULT_BARS)
    parser.add_argument("--temperature", type=float, default=config.DEFAULT_TEMPERATURE)
    parser.add_argument("--top_p", type=float, default=config.DEFAULT_TOP_P)
    parser.add_argument("--top_k", type=int, default=config.DEFAULT_TOP_K)
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=config.DEFAULT_REPETITION_PENALTY,
    )
    parser.add_argument("--seed_midi", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=config.OUTPUTS_DIR / "generated_arrangement.mid",
    )
    parser.add_argument("--checkpoint", type=Path, default=config.BEST_MODEL_DIR)
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=config.DEFAULT_MAX_NEW_TOKENS,
    )
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    out_file, info = generate_arrangement(
        bars=args.bars,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        seed_midi=args.seed_midi,
        output_path=args.output,
        checkpoint_dir=args.checkpoint,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    print(f"Generated MIDI saved to: {out_file}")
    print(
        f"Mode={info['mode']} | Device={info['device']} | "
        f"GeneratedTokens={info['generated_tokens']} | "
        f"Tracks={info['num_tracks']} | TotalNotes={info['total_notes']}"
    )
    if info["fallback_enriched_roles"]:
        print(
            "Note: Undertrained checkpoint enriched missing core roles: "
            + ", ".join(info["fallback_enriched_roles"])
        )
    for track in info["tracks"]:
        print(
            f"  - {track['name']} | program={track['program']} | "
            f"is_drum={track['is_drum']} | notes={track['notes']}"
        )


if __name__ == "__main__":
    main()
