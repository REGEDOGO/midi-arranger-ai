"""Central configuration for the midi-arranger-ai project."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import miditok

# ==============================================================================
# Directory & File Paths
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_MIDI_DIR = DATA_DIR / "raw_midi"
PROCESSED_DIR = DATA_DIR / "processed"
TOKENIZER_PATH = PROCESSED_DIR / "tokenizer.json"
DATASET_PATH = PROCESSED_DIR / "dataset.pt"

CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
BEST_MODEL_DIR = CHECKPOINTS_DIR / "best_model"
LATEST_MODEL_DIR = CHECKPOINTS_DIR / "latest_model"
OUTPUTS_DIR = BASE_DIR / "outputs"

# ==============================================================================
# Tokenizer Configuration (REMI+ + BPE)
# ==============================================================================
PITCH_RANGE = (21, 109)
BEAT_RES = {(0, 4): 8, (4, 12): 4}
NUM_VELOCITIES = 32
SPECIAL_TOKENS = ["PAD", "BOS", "EOS", "MASK"]

USE_CHORDS = True
USE_RESTS = True
USE_TEMPOS = True
USE_TIME_SIGNATURES = True
USE_PROGRAMS = True
ONE_TOKEN_STREAM_FOR_PROGRAMS = True
PROGRAMS = list(range(-1, 128))  # -1 = Drums (Channel 10), 0..127 = General MIDI
NUM_TEMPOS = 32
TEMPO_RANGE = (50, 200)
BPE_VOCAB_SIZE = 16384

# ==============================================================================
# Dataset Filtering & Sequence Chunking
# ==============================================================================
MIN_BARS = 8
MIN_NOTES = 16
MAX_SEQ_LEN = 2048
SEQ_STRIDE = 1024
MIN_SEQ_LEN = 32

# ==============================================================================
# Model Hyperparameters (LlamaForCausalLM ~42M params)
# ==============================================================================
HIDDEN_SIZE = 512
INTERMEDIATE_SIZE = 1376
NUM_HIDDEN_LAYERS = 8
NUM_ATTENTION_HEADS = 8
NUM_KEY_VALUE_HEADS = 8
MAX_POSITION_EMBEDDINGS = 2048
MODEL_MIN_VOCAB_SIZE = 16384
RMS_NORM_EPS = 1e-6
ROPE_THETA = 10000.0

# ==============================================================================
# Training Defaults
# ==============================================================================
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4
EPOCHS = 20
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05
MAX_GRAD_NORM = 1.0
VAL_SPLIT = 0.1
SEED = 42

# ==============================================================================
# Generation & FL Studio Track Export Settings
# ==============================================================================
DEFAULT_BARS = 16
DEFAULT_TEMPERATURE = 0.9
DEFAULT_TOP_P = 0.92
DEFAULT_TOP_K = 50
DEFAULT_REPETITION_PENALTY = 1.05
DEFAULT_MAX_NEW_TOKENS = 1024

GM_PROGRAM_NAMES: dict[int, str] = {
    -1: "Drums (Channel 10)",
    0: "Acoustic Grand Piano (Chords)",
    1: "Bright Acoustic Piano",
    2: "Electric Grand Piano",
    4: "Electric Piano 1",
    5: "Electric Piano 2",
    16: "Drawbar Organ",
    24: "Acoustic Guitar (Nylon)",
    25: "Acoustic Guitar (Steel)",
    26: "Electric Guitar (Jazz)",
    27: "Electric Guitar (Clean)",
    29: "Overdriven Guitar",
    30: "Distortion Guitar",
    32: "Acoustic Bass",
    33: "Electric Bass (Finger)",
    34: "Electric Bass (Pick)",
    35: "Fretless Bass",
    36: "Slap Bass 1",
    38: "Synth Bass 1",
    39: "Synth Bass 2",
    40: "Violin",
    48: "String Ensemble 1",
    49: "String Ensemble 2",
    50: "Synth Strings 1",
    52: "Choir Aahs",
    56: "Trumpet",
    65: "Alto Sax",
    73: "Flute",
    80: "Synth Lead (Square)",
    81: "Synth Lead (Sawtooth)",
    88: "Synth Pad (New Age)",
    89: "Synth Pad (Warm)",
    90: "Synth Pad (Polysynth)",
}


def ensure_directories() -> None:
    """Create standard workspace directories if they do not exist."""
    for directory in (
        DATA_DIR,
        RAW_MIDI_DIR,
        PROCESSED_DIR,
        CHECKPOINTS_DIR,
        OUTPUTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def create_tokenizer_config() -> miditok.TokenizerConfig:
    """Build the TokenizerConfig for multitrack REMI+ with drums (-1)."""
    return miditok.TokenizerConfig(
        pitch_range=PITCH_RANGE,
        beat_res=BEAT_RES,
        num_velocities=NUM_VELOCITIES,
        special_tokens=SPECIAL_TOKENS,
        use_chords=USE_CHORDS,
        use_rests=USE_RESTS,
        use_tempos=USE_TEMPOS,
        use_time_signatures=USE_TIME_SIGNATURES,
        use_programs=USE_PROGRAMS,
        one_token_stream_for_programs=ONE_TOKEN_STREAM_FOR_PROGRAMS,
        programs=PROGRAMS,
        num_tempos=NUM_TEMPOS,
        tempo_range=TEMPO_RANGE,
    )


def load_or_create_tokenizer(tokenizer_path: Path | None = None) -> miditok.REMI:
    """Load an existing REMI+ tokenizer JSON or create a fresh instance."""
    target_path = Path(tokenizer_path) if tokenizer_path is not None else TOKENIZER_PATH
    if target_path.is_file():
        return miditok.REMI(params=target_path)
    return miditok.REMI(tokenizer_config=create_tokenizer_config())


def _resolve_special_token_id(tokenizer: miditok.REMI, token_prefix: str, fallback: int) -> int:
    """Resolve a special token ID from MidiTok base/trained vocabulary."""
    candidates = [f"{token_prefix}_None", token_prefix]
    vocab = tokenizer.vocab
    for candidate in candidates:
        if candidate in vocab:
            token_id = int(vocab[candidate])
            # If the tokenizer has a BPE model, verify if the base byte maps cleanly
            if tokenizer.is_trained and hasattr(tokenizer, "_vocab_base_id_to_byte"):
                base_byte = tokenizer._vocab_base_id_to_byte.get(token_id)
                model_vocab = tokenizer.vocab_model
                if base_byte is not None and model_vocab is not None and base_byte in model_vocab:
                    return int(model_vocab[base_byte])
            return token_id
    return fallback


def get_special_token_ids(tokenizer: miditok.REMI) -> dict[str, int]:
    """Return PAD, BOS, EOS, and MASK token IDs aligned with the tokenizer."""
    return {
        "pad_token_id": _resolve_special_token_id(tokenizer, "PAD", 0),
        "bos_token_id": _resolve_special_token_id(tokenizer, "BOS", 1),
        "eos_token_id": _resolve_special_token_id(tokenizer, "EOS", 2),
        "mask_token_id": _resolve_special_token_id(tokenizer, "MASK", 3),
    }


def get_gm_track_name(program: int, is_drum: bool = False) -> str:
    """Return a clean, FL Studio-friendly track name for a MIDI program."""
    if is_drum or program == -1:
        return GM_PROGRAM_NAMES[-1]
    if program in GM_PROGRAM_NAMES:
        return f"{GM_PROGRAM_NAMES[program]} (GM {program})"
    return f"Instrument GM {program}"


def get_llama_rope_kwargs() -> dict[str, Any]:
    """Return RoPE configuration compatible with transformers v4/v5 LlamaConfig."""
    return {"rope_parameters": {"rope_type": "default", "rope_theta": ROPE_THETA}}
