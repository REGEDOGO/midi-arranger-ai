"""Modular DAW engines for midi-arranger-ai (VST3, Mastering FX, Chords, Stems, Audio-to-MIDI, FL Bridge)."""

from __future__ import annotations

import os
import platform
import uuid
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import symusic

import config

# Safe optional imports so missing heavy/native libs never block startup
try:
    import pedalboard
    from pedalboard import (
        Chorus,
        Compressor,
        Delay,
        Distortion,
        Gain,
        HighShelfFilter,
        Limiter,
        LowShelfFilter,
        PeakFilter,
        Pedalboard,
        Reverb,
    )

    HAS_PEDALBOARD = True
except Exception:
    pedalboard = None  # type: ignore[assignment]
    HAS_PEDALBOARD = False

try:
    import mido

    HAS_MIDO = True
except Exception:
    mido = None  # type: ignore[assignment]
    HAS_MIDO = False

try:
    import soundfile as sf

    HAS_SOUNDFILE = True
except Exception:
    sf = None  # type: ignore[assignment]
    HAS_SOUNDFILE = False

try:
    import librosa

    HAS_LIBROSA = True
except Exception:
    librosa = None  # type: ignore[assignment]
    HAS_LIBROSA = False

try:
    from scipy import signal as scipy_signal
    from scipy.ndimage import median_filter

    HAS_SCIPY = True
except Exception:
    scipy_signal = None  # type: ignore[assignment]
    median_filter = None  # type: ignore[assignment]
    HAS_SCIPY = False

try:
    import demucs.api  # type: ignore[import-not-found]

    HAS_DEMUCS = True
except Exception:
    HAS_DEMUCS = False

try:
    import basic_pitch  # type: ignore[import-not-found]

    HAS_BASIC_PITCH = True
except Exception:
    HAS_BASIC_PITCH = False

try:
    import psutil

    HAS_PSUTIL = True
except Exception:
    psutil = None  # type: ignore[assignment]
    HAS_PSUTIL = False


SAMPLE_RATE = 44100


def get_capabilities() -> dict[str, bool]:
    """Return availability flags for optional audio and MIDI libraries."""
    return {
        "pedalboard": HAS_PEDALBOARD,
        "mido": HAS_MIDO,
        "soundfile": HAS_SOUNDFILE,
        "librosa": HAS_LIBROSA,
        "scipy": HAS_SCIPY,
        "demucs": HAS_DEMUCS,
        "basic_pitch": HAS_BASIC_PITCH,
        "psutil": HAS_PSUTIL,
    }


def load_audio_stereo(audio_path: Path, target_sr: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Load WAV/MP3/FLAC audio as float32 stereo (2, N) array."""
    path_str = str(audio_path)
    audio: np.ndarray | None = None
    sr = target_sr

    if HAS_LIBROSA:
        try:
            y, sr_loaded = librosa.load(path_str, sr=target_sr, mono=False)
            if y.ndim == 1:
                audio = np.stack([y, y], axis=0)
            elif y.shape[0] == 1:
                audio = np.repeat(y, 2, axis=0)
            else:
                audio = y[:2]
            sr = int(sr_loaded)
        except Exception:
            audio = None

    if audio is None and HAS_SOUNDFILE:
        try:
            data, sr_loaded = sf.read(path_str, dtype="float32", always_2d=True)
            # data shape is (N, C) -> transpose to (2, N)
            if data.shape[1] == 1:
                audio = np.repeat(data.T, 2, axis=0)
            else:
                audio = data[:, :2].T
            sr = int(sr_loaded)
            if sr != target_sr and HAS_SCIPY:
                num_samples = max(1, int(round(audio.shape[1] * target_sr / sr)))
                audio = np.stack(
                    [scipy_signal.resample(audio[0], num_samples), scipy_signal.resample(audio[1], num_samples)],
                    axis=0,
                )
                sr = target_sr
        except Exception:
            audio = None

    if audio is None:
        raise RuntimeError(f"Could not decode audio file: {audio_path}")

    return np.asarray(audio, dtype=np.float32), sr


def save_audio_stereo(audio_path: Path, audio_stereo: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Save a (2, N) or (N, 2) float32 array as a WAV file."""
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio_stereo, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    if arr.shape[0] == 2 and arr.shape[1] != 2:
        arr_nc = arr.T
    else:
        arr_nc = arr
    arr_nc = np.clip(arr_nc, -1.0, 1.0)

    if HAS_SOUNDFILE:
        sf.write(str(audio_path), arr_nc, sample_rate, subtype="PCM_16")
    elif HAS_SCIPY:
        from scipy.io import wavfile

        pcm = (arr_nc * 32767.0).astype(np.int16)
        wavfile.write(str(audio_path), sample_rate, pcm)
    else:
        raise RuntimeError("No audio writer (soundfile or scipy) installed.")


def compute_waveform_peaks(audio_stereo: np.ndarray, num_points: int = 64) -> list[float]:
    """Downsample stereo audio into normalized envelope peaks for UI clips."""
    mono = np.mean(np.abs(audio_stereo), axis=0) if audio_stereo.ndim == 2 else np.abs(audio_stereo)
    if len(mono) == 0:
        return [0.0] * num_points
    chunks = np.array_split(mono, num_points)
    peaks = [float(np.max(c)) if len(c) > 0 else 0.0 for c in chunks]
    max_val = max(peaks) if peaks else 1.0
    if max_val > 1e-6:
        peaks = [round(p / max_val, 3) for p in peaks]
    return peaks


# ==============================================================================
# 1. Smart Chord & Scale Assistant
# ==============================================================================
class ChordScaleAssistant:
    """Music theory engine for scale highlighting, chord progressions, and basslines."""

    KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    SCALES: dict[str, list[int]] = {
        "Minor": [0, 2, 3, 5, 7, 8, 10],
        "Major": [0, 2, 4, 5, 7, 9, 11],
        "Dorian": [0, 2, 3, 5, 7, 9, 10],
        "Phrygian": [0, 1, 3, 5, 7, 8, 10],
        "Harmonic Minor": [0, 2, 3, 5, 7, 8, 11],
        "Pentatonic Minor": [0, 3, 5, 7, 10],
        "Blues": [0, 3, 5, 6, 7, 10],
    }
    MOOD_PRESETS: dict[str, dict[str, Any]] = {
        "Dark Trap": {
            "default_scale": "Minor",
            "degrees": [0, 5, 4, 5],
            "romans": ["i", "VI", "v", "VI"],
            "seventh": False,
            "bpm_range": (132, 150),
            "description": "Ciemne akordy molowe z głębokim 808 i rollami hi-hat",
        },
        "Lo-Fi": {
            "default_scale": "Dorian",
            "degrees": [1, 4, 0, 5],
            "romans": ["ii7", "V7", "Imaj7", "vi7"],
            "seventh": True,
            "bpm_range": (72, 90),
            "description": "Ciepłe akordy septymowe i zrelaksowany groove boom-bap",
        },
        "Pop": {
            "default_scale": "Major",
            "degrees": [0, 4, 5, 3],
            "romans": ["I", "V", "vi", "IV"],
            "seventh": False,
            "bpm_range": (105, 128),
            "description": "Klasyczna progresja stadionowa o wysokiej chwytliwości",
        },
        "Cinematic": {
            "default_scale": "Harmonic Minor",
            "degrees": [0, 5, 2, 6],
            "romans": ["i", "VI", "III+", "vii°"],
            "seventh": True,
            "bpm_range": (80, 110),
            "description": "Epickie, filmowe napięcie z szerokim voicingiem",
        },
        "Synthwave": {
            "default_scale": "Minor",
            "degrees": [0, 5, 3, 4],
            "romans": ["i", "VI", "iv", "v"],
            "seventh": False,
            "bpm_range": (100, 122),
            "description": "Retro klimat lat 80. z pulsującym basem ósemkowym",
        },
        "Neo-Soul": {
            "default_scale": "Minor",
            "degrees": [3, 4, 2, 5],
            "romans": ["iv9", "v7", "III7", "VI9"],
            "seventh": True,
            "bpm_range": (82, 98),
            "description": "Bogate harmonie jazzowo-soulowe",
        },
        "Drill": {
            "default_scale": "Phrygian",
            "degrees": [0, 1, 0, 4],
            "romans": ["i", "bII", "i", "v"],
            "seventh": False,
            "bpm_range": (138, 146),
            "description": "Mroczne półtonowe napięcie pod UK/NY Drill",
        },
    }

    @classmethod
    def get_presets(cls) -> list[dict[str, Any]]:
        """Return mood/progression presets for the Browser and Assistant."""
        presets = []
        for mood, cfg in cls.MOOD_PRESETS.items():
            presets.append(
                {
                    "id": f"preset_{mood.lower().replace(' ', '_').replace('-', '_')}",
                    "name": mood,
                    "default_scale": cfg["default_scale"],
                    "romans": cfg["romans"],
                    "seventh": cfg["seventh"],
                    "bpm_range": cfg["bpm_range"],
                    "description": cfg["description"],
                }
            )
        return presets

    @classmethod
    def get_scale_info(cls, key: str = "C", scale_name: str = "Minor") -> dict[str, Any]:
        """Return pitch classes and MIDI notes belonging to the selected scale."""
        norm_key = key if key in cls.KEYS else "C"
        root_pc = cls.KEYS.index(norm_key)
        intervals = cls.SCALES.get(scale_name, cls.SCALES["Minor"])
        pitch_classes = sorted({(root_pc + iv) % 12 for iv in intervals})
        midi_notes = [n for n in range(24, 109) if (n % 12) in pitch_classes]
        note_names = [cls.KEYS[pc] for pc in pitch_classes]
        return {
            "key": norm_key,
            "scale": scale_name if scale_name in cls.SCALES else "Minor",
            "root_pitch_class": root_pc,
            "scale_pitch_classes": pitch_classes,
            "scale_note_names": note_names,
            "scale_midi_notes": midi_notes,
        }

    @classmethod
    def generate_progression(
        cls,
        key: str = "C",
        scale_name: str = "Minor",
        mood: str = "Dark Trap",
        bars: int = 4,
        bpm: float = 135.0,
        octave: int = 4,
    ) -> dict[str, Any]:
        """Generate chord progression, matching bassline, and scale-highlighting data."""
        scale_info = cls.get_scale_info(key=key, scale_name=scale_name)
        root_pc = scale_info["root_pitch_class"]
        intervals = cls.SCALES.get(scale_info["scale"], cls.SCALES["Minor"])
        preset = cls.MOOD_PRESETS.get(mood, cls.MOOD_PRESETS["Dark Trap"])
        degrees: list[int] = preset["degrees"]
        romans: list[str] = preset["romans"]
        use_seventh: bool = bool(preset["seventh"])

        chords_out: list[dict[str, Any]] = []
        chord_notes: list[dict[str, Any]] = []
        bass_notes: list[dict[str, Any]] = []
        lead_notes: list[dict[str, Any]] = []
        drum_notes: list[dict[str, Any]] = []

        base_midi = (octave + 1) * 12 + root_pc  # C4 = 60 when octave=4
        note_counter = 1

        for bar in range(max(1, bars)):
            idx = bar % len(degrees)
            deg = degrees[idx] % len(intervals)
            chord_root = base_midi + intervals[deg]

            def _interval_step(offset_steps: int) -> int:
                target_idx = (deg + offset_steps) % len(intervals)
                val = intervals[target_idx] - intervals[deg]
                if val <= 0:
                    val += 12
                return val

            third = _interval_step(2)
            fifth = _interval_step(4)
            chord_pitches = [chord_root, chord_root + third, chord_root + fifth]
            if use_seventh and len(intervals) >= 7:
                seventh = _interval_step(6)
                chord_pitches.append(chord_root + seventh)

            # Determine chord label
            chord_pc = chord_root % 12
            chord_name_root = cls.KEYS[chord_pc]
            quality = "m" if third == 3 else ""
            if use_seventh:
                quality += "7"

            start_beat = float(bar * 4)
            duration_beat = 3.75
            chords_out.append(
                {
                    "bar": bar,
                    "name": f"{chord_name_root}{quality}",
                    "roman": romans[idx % len(romans)],
                    "root_midi": chord_root,
                    "pitches": chord_pitches,
                    "start_beat": start_beat,
                    "duration_beat": duration_beat,
                }
            )

            for p in chord_pitches:
                chord_notes.append(
                    {
                        "id": f"ch_{note_counter}",
                        "pitch": p,
                        "start_beat": start_beat,
                        "duration_beat": duration_beat,
                        "velocity": 82,
                    }
                )
                note_counter += 1

            # Auto-matched bassline
            bass_root = chord_root - 24
            while bass_root < 31:
                bass_root += 12
            if mood in {"Dark Trap", "Drill"}:
                bass_pattern = [(0.0, 1.5, 0, 108), (1.5, 1.0, 0, 98), (2.5, 1.25, fifth, 104)]
            elif mood == "Synthwave":
                bass_pattern = [(b * 0.5, 0.4, 0 if b % 2 == 0 else 12, 96) for b in range(8)]
            else:
                bass_pattern = [(0.0, 1.5, 0, 96), (2.0, 0.8, fifth, 88), (3.0, 0.8, 0, 92)]

            for b_off, b_dur, semi, vel in bass_pattern:
                bass_notes.append(
                    {
                        "id": f"bs_{note_counter}",
                        "pitch": bass_root + semi,
                        "start_beat": start_beat + b_off,
                        "duration_beat": b_dur,
                        "velocity": vel,
                    }
                )
                note_counter += 1

            # Complementary lead motif in scale
            motif_steps = [0, 2, 4, 2] if bar % 2 == 0 else [4, 3, 2, 0]
            for m_i, m_deg in enumerate(motif_steps):
                pitch = base_midi + 12 + intervals[(deg + m_deg) % len(intervals)]
                lead_notes.append(
                    {
                        "id": f"ld_{note_counter}",
                        "pitch": pitch,
                        "start_beat": start_beat + float(m_i),
                        "duration_beat": 0.75,
                        "velocity": 94,
                    }
                )
                note_counter += 1

            # Groove drum pattern
            for step in range(16):
                beat = start_beat + step * 0.25
                if step % 2 == 0 or (mood in {"Dark Trap", "Drill"} and step in {11, 13, 15}):
                    drum_notes.append(
                        {
                            "id": f"dr_{note_counter}",
                            "pitch": 42,
                            "start_beat": beat,
                            "duration_beat": 0.2,
                            "velocity": 80,
                        }
                    )
                    note_counter += 1
                if step in {0, 6, 10} if mood in {"Dark Trap", "Drill"} else step in {0, 8}:
                    drum_notes.append(
                        {
                            "id": f"dr_{note_counter}",
                            "pitch": 36,
                            "start_beat": beat,
                            "duration_beat": 0.4,
                            "velocity": 112,
                        }
                    )
                    note_counter += 1
                if step in {4, 12}:
                    drum_notes.append(
                        {
                            "id": f"dr_{note_counter}",
                            "pitch": 38,
                            "start_beat": beat,
                            "duration_beat": 0.4,
                            "velocity": 102,
                        }
                    )
                    note_counter += 1

        return {
            **scale_info,
            "mood": mood,
            "bars": bars,
            "bpm": bpm,
            "chords": chords_out,
            "chord_notes": chord_notes,
            "bass_notes": bass_notes,
            "lead_notes": lead_notes,
            "drum_notes": drum_notes,
        }


# ==============================================================================
# 2. VST3 Plugin Scanner, Host & Software Synth Fallback
# ==============================================================================
class VST3PluginManager:
    """Scans OS VST3 paths via pedalboard and renders MIDI through VST3 or fallback synth."""

    def __init__(self) -> None:
        self.plugins: dict[str, dict[str, Any]] = {}
        self.channel_instruments: dict[str, str] = {}
        self.scan_plugins()

    @staticmethod
    def get_default_vst3_paths() -> list[Path]:
        """Return OS-standard VST3 plugin directories."""
        paths: list[Path] = [config.BASE_DIR / "plugins" / "vst3"]
        sys_name = platform.system().lower()
        if "windows" in sys_name:
            paths.extend(
                [
                    Path(r"C:\Program Files\Common Files\VST3"),
                    Path(r"C:\Program Files (x86)\Common Files\VST3"),
                ]
            )
        elif "darwin" in sys_name:
            paths.extend(
                [
                    Path("/Library/Audio/Plug-Ins/VST3"),
                    Path.home() / "Library" / "Audio" / "Plug-Ins" / "VST3",
                ]
            )
        else:
            paths.extend(
                [
                    Path.home() / ".vst3",
                    Path("/usr/lib/vst3"),
                    Path("/usr/local/lib/vst3"),
                ]
            )
        return paths

    def _register_builtin_plugins(self) -> None:
        """Register built-in internal synths and Pedalboard DSP FX processors."""
        builtins = [
            {
                "id": "builtin_synth_drums",
                "name": "FL-Synth DrumSampler",
                "vendor": "MIDI Arranger AI",
                "format": "Internal Synth",
                "category": "instrument",
                "path": "builtin://drumsampler",
                "is_external": False,
                "parameters": [
                    {"name": "punch", "label": "Punch", "min": 0.0, "max": 1.0, "default": 0.75, "value": 0.75, "unit": ""},
                    {"name": "tone", "label": "Tone", "min": 0.0, "max": 1.0, "default": 0.55, "value": 0.55, "unit": ""},
                ],
            },
            {
                "id": "builtin_synth_808",
                "name": "FL-Synth 808 SubBass",
                "vendor": "MIDI Arranger AI",
                "format": "Internal Synth",
                "category": "instrument",
                "path": "builtin://808sub",
                "is_external": False,
                "parameters": [
                    {"name": "drive", "label": "Sub Drive", "min": 0.0, "max": 1.0, "default": 0.35, "value": 0.35, "unit": ""},
                    {"name": "glide", "label": "Glide", "min": 0.0, "max": 0.5, "default": 0.05, "value": 0.05, "unit": "s"},
                ],
            },
            {
                "id": "builtin_synth_keys",
                "name": "FL-Synth Rhodes Keys",
                "vendor": "MIDI Arranger AI",
                "format": "Internal Synth",
                "category": "instrument",
                "path": "builtin://rhodes",
                "is_external": False,
                "parameters": [
                    {"name": "warmth", "label": "Warmth", "min": 0.0, "max": 1.0, "default": 0.7, "value": 0.7, "unit": ""},
                    {"name": "release", "label": "Release", "min": 0.05, "max": 2.0, "default": 0.35, "value": 0.35, "unit": "s"},
                ],
            },
            {
                "id": "builtin_synth_lead",
                "name": "FL-Synth PolyLead",
                "vendor": "MIDI Arranger AI",
                "format": "Internal Synth",
                "category": "instrument",
                "path": "builtin://polylead",
                "is_external": False,
                "parameters": [
                    {"name": "detune", "label": "Detune", "min": 0.0, "max": 1.0, "default": 0.4, "value": 0.4, "unit": ""},
                    {"name": "cutoff", "label": "Filter Cutoff", "min": 200.0, "max": 12000.0, "default": 4200.0, "value": 4200.0, "unit": "Hz"},
                ],
            },
            {
                "id": "pb_parametric_eq",
                "name": "Pedalboard 4-Band EQ",
                "vendor": "Spotify Pedalboard",
                "format": "Built-in DSP",
                "category": "effect",
                "path": "pedalboard://eq4",
                "is_external": False,
                "parameters": [
                    {"name": "low_db", "label": "Low (100Hz)", "min": -12.0, "max": 12.0, "default": 0.0, "value": 0.0, "unit": "dB"},
                    {"name": "high_db", "label": "High (8kHz)", "min": -12.0, "max": 12.0, "default": 0.0, "value": 0.0, "unit": "dB"},
                ],
            },
            {
                "id": "pb_compressor",
                "name": "Pedalboard Compressor",
                "vendor": "Spotify Pedalboard",
                "format": "Built-in DSP",
                "category": "effect",
                "path": "pedalboard://compressor",
                "is_external": False,
                "parameters": [
                    {"name": "threshold_db", "label": "Threshold", "min": -40.0, "max": 0.0, "default": -16.0, "value": -16.0, "unit": "dB"},
                    {"name": "ratio", "label": "Ratio", "min": 1.0, "max": 12.0, "default": 3.5, "value": 3.5, "unit": ":1"},
                ],
            },
            {
                "id": "pb_saturator",
                "name": "Pedalboard Saturator",
                "vendor": "Spotify Pedalboard",
                "format": "Built-in DSP",
                "category": "effect",
                "path": "pedalboard://saturator",
                "is_external": False,
                "parameters": [
                    {"name": "drive_db", "label": "Drive", "min": 0.0, "max": 24.0, "default": 4.0, "value": 4.0, "unit": "dB"},
                ],
            },
            {
                "id": "pb_reverb",
                "name": "Pedalboard Studio Reverb",
                "vendor": "Spotify Pedalboard",
                "format": "Built-in DSP",
                "category": "effect",
                "path": "pedalboard://reverb",
                "is_external": False,
                "parameters": [
                    {"name": "room_size", "label": "Room Size", "min": 0.0, "max": 1.0, "default": 0.45, "value": 0.45, "unit": ""},
                    {"name": "wet_level", "label": "Wet Mix", "min": 0.0, "max": 1.0, "default": 0.25, "value": 0.25, "unit": ""},
                ],
            },
            {
                "id": "pb_delay",
                "name": "Pedalboard Stereo Delay",
                "vendor": "Spotify Pedalboard",
                "format": "Built-in DSP",
                "category": "effect",
                "path": "pedalboard://delay",
                "is_external": False,
                "parameters": [
                    {"name": "delay_seconds", "label": "Time", "min": 0.05, "max": 1.0, "default": 0.375, "value": 0.375, "unit": "s"},
                    {"name": "feedback", "label": "Feedback", "min": 0.0, "max": 0.85, "default": 0.3, "value": 0.3, "unit": ""},
                ],
            },
            {
                "id": "pb_limiter",
                "name": "Pedalboard Maximizer / Limiter",
                "vendor": "Spotify Pedalboard",
                "format": "Built-in DSP",
                "category": "effect",
                "path": "pedalboard://limiter",
                "is_external": False,
                "parameters": [
                    {"name": "threshold_db", "label": "Ceiling", "min": -12.0, "max": -0.1, "default": -0.8, "value": -0.8, "unit": "dB"},
                ],
            },
        ]
        for plugin in builtins:
            self.plugins[plugin["id"]] = plugin

    def scan_plugins(self, extra_paths: list[str] | None = None) -> dict[str, Any]:
        """Scan system VST3 directories and collect external + built-in plugins."""
        self.plugins.clear()
        self._register_builtin_plugins()

        search_dirs = self.get_default_vst3_paths()
        if extra_paths:
            search_dirs.extend(Path(p) for p in extra_paths if p)

        scanned_dirs: list[str] = []
        external_count = 0

        for directory in search_dirs:
            dir_str = str(directory)
            if dir_str not in scanned_dirs:
                scanned_dirs.append(dir_str)
            if not directory.exists():
                continue

            for vst_path in directory.rglob("*.vst3"):
                plugin_id = f"vst3_{vst_path.stem.lower().replace(' ', '_')}"
                params_list: list[dict[str, Any]] = []
                category = "effect"
                vendor = "External VST3"

                if HAS_PEDALBOARD:
                    try:
                        loaded = pedalboard.load_plugin(str(vst_path))
                        if getattr(loaded, "is_instrument", False):
                            category = "instrument"
                        vendor = str(getattr(loaded, "manufacturer_name", vendor))
                        for p_name, p_obj in list(getattr(loaded, "parameters", {}).items())[:16]:
                            params_list.append(
                                {
                                    "name": str(p_name),
                                    "label": str(p_name),
                                    "min": float(getattr(p_obj, "min_value", 0.0)),
                                    "max": float(getattr(p_obj, "max_value", 1.0)),
                                    "default": float(getattr(p_obj, "raw_value", 0.5)),
                                    "value": float(getattr(p_obj, "raw_value", 0.5)),
                                    "unit": str(getattr(p_obj, "label", "")),
                                }
                            )
                    except Exception:
                        pass

                self.plugins[plugin_id] = {
                    "id": plugin_id,
                    "name": vst_path.stem,
                    "vendor": vendor,
                    "format": "VST3",
                    "category": category,
                    "path": str(vst_path),
                    "is_external": True,
                    "parameters": params_list,
                }
                external_count += 1

        return {
            "total": len(self.plugins),
            "external_vst3_count": external_count,
            "scanned_directories": scanned_dirs,
            "pedalboard_available": HAS_PEDALBOARD,
            "plugins": list(self.plugins.values()),
        }

    def list_plugins(self) -> list[dict[str, Any]]:
        return list(self.plugins.values())

    def assign_instrument(self, channel_id: str, plugin_id: str) -> dict[str, Any]:
        if plugin_id not in self.plugins:
            raise KeyError(f"Unknown plugin ID: {plugin_id}")
        self.channel_instruments[channel_id] = plugin_id
        return {"channel_id": channel_id, "plugin": self.plugins[plugin_id]}

    @staticmethod
    def _midi_to_hz(pitch: int) -> float:
        return 440.0 * (2.0 ** ((pitch - 69) / 12.0))

    @classmethod
    def _synth_drum_hit(cls, pitch: int, duration_samples: int, sr: int) -> np.ndarray:
        n = max(128, min(duration_samples, int(0.6 * sr)))
        t = np.arange(n, dtype=np.float32) / sr
        rng = np.random.default_rng(pitch + 17)
        if pitch in {35, 36}:  # Kick
            freq_env = 52.0 + 115.0 * np.exp(-t * 36.0)
            phase = 2.0 * np.pi * np.cumsum(freq_env) / sr
            amp = np.exp(-t * 9.5)
            return (np.sin(phase) * amp * 0.95).astype(np.float32)
        if pitch in {38, 39, 40}:  # Snare / Clap
            body = np.sin(2.0 * np.pi * 185.0 * t) * np.exp(-t * 18.0)
            noise = rng.normal(0.0, 0.45, size=n).astype(np.float32) * np.exp(-t * 14.0)
            return np.tanh((body * 0.55 + noise) * 1.3).astype(np.float32)
        # Hi-hat / Percussion
        decay = 28.0 if pitch in {42, 44} else 8.5
        noise = rng.normal(0.0, 0.35, size=n).astype(np.float32)
        metallic = np.sin(2.0 * np.pi * 6400.0 * t) * 0.15 + np.sin(2.0 * np.pi * 9200.0 * t) * 0.1
        hp = np.diff(noise, prepend=0.0)
        return ((hp * 0.8 + metallic) * np.exp(-t * decay)).astype(np.float32)

    @classmethod
    def _synth_melodic_note(
        cls,
        pitch: int,
        duration_samples: int,
        role: str,
        sr: int,
    ) -> np.ndarray:
        n = max(64, duration_samples)
        t = np.arange(n, dtype=np.float32) / sr
        freq = cls._midi_to_hz(pitch)

        attack = min(n // 4, int(0.012 * sr))
        release = min(n // 2, int(0.08 * sr))
        env = np.ones(n, dtype=np.float32)
        if attack > 0:
            env[:attack] = np.linspace(0.0, 1.0, attack, dtype=np.float32)
        if release > 0:
            env[-release:] = np.linspace(1.0, 0.0, release, dtype=np.float32)

        if role == "bass":
            wave = (
                0.78 * np.sin(2.0 * np.pi * freq * t)
                + 0.22 * np.sin(2.0 * np.pi * (freq * 2.0) * t)
            )
            wave = np.tanh(wave * 1.4)
        elif role == "chords":
            wave = (
                0.55 * np.sin(2.0 * np.pi * freq * t)
                + 0.28 * np.sin(2.0 * np.pi * (freq * 2.0) * t) * np.exp(-t * 2.5)
                + 0.15 * np.sin(2.0 * np.pi * (freq * 3.0) * t) * np.exp(-t * 5.0)
            )
        else:
            # Lead / PolySynth with gentle detune
            s1 = np.sin(2.0 * np.pi * freq * t) + 0.35 * np.sin(2.0 * np.pi * freq * 2.0 * t)
            s2 = np.sin(2.0 * np.pi * (freq * 1.004) * t) + 0.25 * np.sin(2.0 * np.pi * freq * 3.0 * t)
            wave = 0.45 * (s1 + s2)

        return (wave * env).astype(np.float32)

    def render_track_audio(
        self,
        track: dict[str, Any],
        bpm: float,
        total_beats: float,
        sample_rate: int = SAMPLE_RATE,
    ) -> np.ndarray:
        """Render a single DAW track dict to float32 stereo (2, N) audio."""
        sec_per_beat = 60.0 / max(40.0, min(250.0, bpm))
        total_samples = max(sample_rate, int(np.ceil((total_beats + 1.0) * sec_per_beat * sample_rate)))
        notes = track.get("notes", [])
        is_drum = bool(track.get("is_drum", False))
        program = int(track.get("program", 0))
        plugin_id = track.get("vst3_plugin_id") or self.channel_instruments.get(str(track.get("id", "")))

        # Check if an external VST3 instrument bundle should render this track directly
        if plugin_id and plugin_id in self.plugins and self.plugins[plugin_id].get("is_external") and HAS_PEDALBOARD:
            ext_path = self.plugins[plugin_id]["path"]
            try:
                vst_inst = pedalboard.load_plugin(ext_path)
                if getattr(vst_inst, "is_instrument", False):
                    midi_msgs = []
                    for note in notes:
                        onset = max(0.0, float(note["start_beat"]) * sec_per_beat)
                        dur = max(0.05, float(note["duration_beat"]) * sec_per_beat)
                        pitch = max(0, min(127, int(note["pitch"])))
                        vel = max(1, min(127, int(note.get("velocity", 100))))
                        midi_msgs.append((bytes([0x90, pitch, vel]), onset))
                        midi_msgs.append((bytes([0x80, pitch, 0]), onset + dur))
                    if midi_msgs:
                        rendered = vst_inst(
                            midi_msgs,
                            duration=(total_samples / sample_rate),
                            sample_rate=sample_rate,
                        )
                        if rendered.ndim == 1:
                            return np.stack([rendered, rendered], axis=0).astype(np.float32)
                        return rendered[:2].astype(np.float32)
            except Exception:
                pass

        # Built-in software synthesizer rendering
        mono = np.zeros(total_samples, dtype=np.float32)
        if is_drum:
            role = "drums"
        elif 32 <= program <= 39:
            role = "bass"
        elif program in set(range(0, 32)) | set(range(40, 56)) | set(range(88, 96)):
            role = "chords"
        else:
            role = "lead"

        for note in notes:
            start_sample = max(0, int(float(note["start_beat"]) * sec_per_beat * sample_rate))
            dur_samples = max(64, int(float(note["duration_beat"]) * sec_per_beat * sample_rate))
            if start_sample >= total_samples:
                continue
            pitch = max(0, min(127, int(note["pitch"])))
            vel_gain = (max(1, min(127, int(note.get("velocity", 100)))) / 127.0) * 0.28

            if is_drum:
                sig = self._synth_drum_hit(pitch, dur_samples, sample_rate) * (vel_gain * 1.4)
            else:
                sig = self._synth_melodic_note(pitch, dur_samples, role, sample_rate) * vel_gain

            end_sample = min(total_samples, start_sample + len(sig))
            mono[start_sample:end_sample] += sig[: end_sample - start_sample]

        pan = max(-1.0, min(1.0, float(track.get("pan", 0.0))))
        vol = max(0.0, min(1.5, float(track.get("volume", 0.85))))
        left_gain = vol * float(np.sqrt(0.5 * (1.0 - pan)))
        right_gain = vol * float(np.sqrt(0.5 * (1.0 + pan)))
        stereo = np.stack([mono * left_gain, mono * right_gain], axis=0)
        return np.clip(stereo, -1.0, 1.0).astype(np.float32)


# ==============================================================================
# 3. Mastering & FX Rack (Pedalboard)
# ==============================================================================
@dataclass
class MasteringFXConfig:
    """7-stage channel/master FX configuration."""

    eq_low_db: float = 1.5
    eq_lowmid_db: float = -0.5
    eq_highmid_db: float = 1.0
    eq_high_db: float = 2.0
    comp_threshold_db: float = -16.0
    comp_ratio: float = 3.0
    comp_attack_ms: float = 12.0
    comp_release_ms: float = 120.0
    sat_drive_db: float = 2.5
    stereo_width: float = 1.15
    reverb_room: float = 0.28
    reverb_wet: float = 0.12
    delay_seconds: float = 0.25
    delay_feedback: float = 0.22
    delay_mix: float = 0.08
    limiter_threshold_db: float = -0.8
    limiter_gain_db: float = 1.5
    enabled: bool = True


class MasteringFXEngine:
    """Manages 16 Mixer Inserts + Master channel with 8 FX slots and LUFS/Peak metering."""

    def __init__(self) -> None:
        self.channels: dict[int, dict[str, Any]] = {}
        self.master_fx = MasteringFXConfig()
        self._init_default_mixer()

    def _init_default_mixer(self) -> None:
        names = {
            0: "Master",
            1: "Drums",
            2: "Bass / 808",
            3: "Chords / Keys",
            4: "Lead / Melody",
            5: "Vocals Stem",
            6: "FX / Perc",
        }
        default_fx_slots = [
            "pb_parametric_eq",
            "pb_compressor",
            "pb_saturator",
            "pb_reverb",
            "pb_delay",
            "pb_limiter",
        ]
        for ch_idx in range(17):
            slots = []
            for s_idx in range(8):
                if ch_idx == 0 and s_idx < len(default_fx_slots):
                    pid = default_fx_slots[s_idx]
                    slots.append({"slot": s_idx, "plugin_id": pid, "enabled": True})
                else:
                    slots.append({"slot": s_idx, "plugin_id": None, "enabled": False})
            self.channels[ch_idx] = {
                "index": ch_idx,
                "name": names.get(ch_idx, f"Insert {ch_idx}"),
                "volume": 0.9 if ch_idx == 0 else 0.85,
                "pan": 0.0,
                "muted": False,
                "solo": False,
                "fx": asdict(MasteringFXConfig()),
                "slots": slots,
            }

    def get_state(self) -> dict[str, Any]:
        return {
            "master_fx": asdict(self.master_fx),
            "channels": [self.channels[i] for i in range(17)],
        }

    def update_channel_slot(
        self,
        channel_index: int,
        slot_index: int,
        plugin_id: str | None,
        enabled: bool = True,
    ) -> dict[str, Any]:
        if channel_index not in self.channels:
            raise KeyError(f"Invalid mixer channel {channel_index}")
        if not 0 <= slot_index < 8:
            raise KeyError(f"Invalid slot index {slot_index}")
        self.channels[channel_index]["slots"][slot_index] = {
            "slot": slot_index,
            "plugin_id": plugin_id,
            "enabled": enabled,
        }
        return self.channels[channel_index]

    def update_fx_params(self, channel_index: int, updates: dict[str, Any]) -> dict[str, Any]:
        if channel_index not in self.channels:
            raise KeyError(f"Invalid mixer channel {channel_index}")
        target_fx = self.channels[channel_index]["fx"]
        for k, v in updates.items():
            if k in target_fx:
                target_fx[k] = float(v) if k != "enabled" else bool(v)
        if "volume" in updates:
            self.channels[channel_index]["volume"] = float(updates["volume"])
        if "pan" in updates:
            self.channels[channel_index]["pan"] = float(updates["pan"])
        if "muted" in updates:
            self.channels[channel_index]["muted"] = bool(updates["muted"])
        if "solo" in updates:
            self.channels[channel_index]["solo"] = bool(updates["solo"])
        if channel_index == 0:
            self.master_fx = MasteringFXConfig(**target_fx)
        return self.channels[channel_index]

    @staticmethod
    def apply_fx_chain(
        audio_stereo: np.ndarray,
        sample_rate: int,
        fx_dict: dict[str, Any],
    ) -> np.ndarray:
        """Process stereo audio through the 7-stage Mastering/FX chain."""
        arr = np.asarray(audio_stereo, dtype=np.float32)
        if not fx_dict.get("enabled", True) or arr.size == 0:
            return arr

        # Stereo mid-side width matrix
        width = float(fx_dict.get("stereo_width", 1.0))
        if arr.shape[0] == 2 and abs(width - 1.0) > 1e-3:
            mid = 0.5 * (arr[0] + arr[1])
            side = 0.5 * (arr[0] - arr[1]) * width
            arr = np.stack([mid + side, mid - side], axis=0).astype(np.float32)

        if HAS_PEDALBOARD:
            plugins: list[Any] = [
                LowShelfFilter(cutoff_frequency_hz=100.0, gain_db=float(fx_dict.get("eq_low_db", 0.0))),
                PeakFilter(cutoff_frequency_hz=400.0, gain_db=float(fx_dict.get("eq_lowmid_db", 0.0)), q=1.0),
                PeakFilter(cutoff_frequency_hz=2500.0, gain_db=float(fx_dict.get("eq_highmid_db", 0.0)), q=1.0),
                HighShelfFilter(cutoff_frequency_hz=8000.0, gain_db=float(fx_dict.get("eq_high_db", 0.0))),
                Compressor(
                    threshold_db=float(fx_dict.get("comp_threshold_db", -16.0)),
                    ratio=max(1.0, float(fx_dict.get("comp_ratio", 3.0))),
                    attack_ms=max(0.5, float(fx_dict.get("comp_attack_ms", 12.0))),
                    release_ms=max(5.0, float(fx_dict.get("comp_release_ms", 120.0))),
                ),
            ]
            sat_drive = float(fx_dict.get("sat_drive_db", 0.0))
            if sat_drive > 0.1:
                plugins.append(Distortion(drive_db=sat_drive))

            rev_wet = float(fx_dict.get("reverb_wet", 0.0))
            if rev_wet > 0.005:
                plugins.append(
                    Reverb(
                        room_size=max(0.0, min(1.0, float(fx_dict.get("reverb_room", 0.28)))),
                        damping=0.45,
                        wet_level=max(0.0, min(1.0, rev_wet)),
                        dry_level=1.0 - min(0.5, rev_wet * 0.5),
                    )
                )

            dly_mix = float(fx_dict.get("delay_mix", 0.0))
            if dly_mix > 0.005:
                plugins.append(
                    Delay(
                        delay_seconds=max(0.02, min(1.5, float(fx_dict.get("delay_seconds", 0.25)))),
                        feedback=max(0.0, min(0.9, float(fx_dict.get("delay_feedback", 0.22)))),
                        mix=max(0.0, min(1.0, dly_mix)),
                    )
                )

            makeup = float(fx_dict.get("limiter_gain_db", 0.0))
            if abs(makeup) > 0.05:
                plugins.append(Gain(gain_db=makeup))

            plugins.append(
                Limiter(
                    threshold_db=min(-0.1, float(fx_dict.get("limiter_threshold_db", -0.8))),
                    release_ms=60.0,
                )
            )
            board = Pedalboard(plugins)
            processed = board(arr, sample_rate)
            return np.clip(processed, -1.0, 1.0).astype(np.float32)

        # Pure NumPy/SciPy fallback soft-clipping limiter
        gain_lin = 10.0 ** (float(fx_dict.get("limiter_gain_db", 0.0)) / 20.0)
        return np.tanh(arr * gain_lin).astype(np.float32)

    @staticmethod
    def compute_eq_curve(fx_dict: dict[str, Any], num_points: int = 32) -> list[dict[str, float]]:
        """Compute approximated EQ frequency response curve for UI display."""
        freqs = np.geomspace(25.0, 18000.0, num_points)
        low_db = float(fx_dict.get("eq_low_db", 0.0))
        lowmid_db = float(fx_dict.get("eq_lowmid_db", 0.0))
        highmid_db = float(fx_dict.get("eq_highmid_db", 0.0))
        high_db = float(fx_dict.get("eq_high_db", 0.0))

        curve: list[dict[str, float]] = []
        for f in freqs:
            log_f = np.log10(f)
            low_w = 1.0 / (1.0 + np.exp((log_f - np.log10(140.0)) * 5.0))
            lm_w = np.exp(-((log_f - np.log10(400.0)) ** 2) / 0.14)
            hm_w = np.exp(-((log_f - np.log10(2500.0)) ** 2) / 0.14)
            high_w = 1.0 / (1.0 + np.exp(-(log_f - np.log10(6500.0)) * 5.0))
            db = low_db * low_w + lowmid_db * lm_w + highmid_db * hm_w + high_db * high_w
            curve.append({"freq": round(float(f), 1), "db": round(float(db), 2)})
        return curve

    @classmethod
    def measure_loudness_and_spectrum(
        cls,
        audio_stereo: np.ndarray,
        sample_rate: int,
        fx_dict: dict[str, Any],
    ) -> dict[str, Any]:
        """Measure Integrated LUFS, Peak dBFS, RMS dBFS, 32-band FFT spectrum, and EQ curve."""
        arr = np.asarray(audio_stereo, dtype=np.float32)
        if arr.size == 0:
            return {
                "lufs": -60.0,
                "peak_db": -60.0,
                "rms_db": -60.0,
                "spectrum": [0.0] * 32,
                "eq_curve": cls.compute_eq_curve(fx_dict),
            }

        peak = float(np.max(np.abs(arr)))
        peak_db = 20.0 * float(np.log10(max(peak, 1e-6)))

        # K-weighted loudness approximation (high-pass 60Hz + high-shelf boost +4dB above 1.5kHz)
        mono = np.mean(arr, axis=0) if arr.ndim == 2 else arr
        if HAS_SCIPY and len(mono) > 128:
            b_hp, a_hp = scipy_signal.butter(2, 60.0 / (0.5 * sample_rate), btype="high")
            weighted = scipy_signal.lfilter(b_hp, a_hp, mono)
        else:
            weighted = mono

        mean_sq = float(np.mean(weighted ** 2))
        lufs = -0.691 + 10.0 * float(np.log10(max(mean_sq, 1e-7)))
        rms = float(np.sqrt(max(float(np.mean(mono ** 2)), 1e-12)))
        rms_db = 20.0 * float(np.log10(max(rms, 1e-6)))

        # 32-band spectrum snapshot
        window_len = min(4096, len(mono))
        seg = mono[:window_len] * np.hanning(window_len)
        fft_mag = np.abs(np.fft.rfft(seg))
        fft_freqs = np.fft.rfftfreq(window_len, d=1.0 / sample_rate)
        band_edges = np.geomspace(25.0, min(18000.0, sample_rate * 0.48), 33)
        spectrum: list[float] = []
        for i in range(32):
            mask = (fft_freqs >= band_edges[i]) & (fft_freqs < band_edges[i + 1])
            val = float(np.mean(fft_mag[mask])) if np.any(mask) else 0.0
            db_norm = max(0.0, min(1.0, (20.0 * np.log10(max(val / max(window_len * 0.1, 1.0), 1e-5)) + 60.0) / 60.0))
            spectrum.append(round(float(db_norm), 3))

        return {
            "lufs": round(float(max(-60.0, min(0.0, lufs))), 2),
            "peak_db": round(float(max(-60.0, min(0.0, peak_db))), 2),
            "rms_db": round(float(max(-60.0, min(0.0, rms_db))), 2),
            "spectrum": spectrum,
            "eq_curve": cls.compute_eq_curve(fx_dict),
        }


# ==============================================================================
# 4. AI Stem Separator (Demucs with Spectral/HPSS Fallback)
# ==============================================================================
class StemSeparatorEngine:
    """Separates uploaded or rendered audio into Vocals, Drums, Bass, and Other stems."""

    @staticmethod
    def separate(
        audio_path: Path,
        output_dir: Path,
        bpm: float = 120.0,
    ) -> dict[str, Any]:
        run_id = uuid.uuid4().hex[:8]
        stem_dir = output_dir / "stems" / f"sep_{run_id}"
        stem_dir.mkdir(parents=True, exist_ok=True)

        audio, sr = load_audio_stereo(audio_path, target_sr=SAMPLE_RATE)
        duration_sec = audio.shape[1] / sr
        duration_bars = max(1.0, duration_sec * (bpm / 60.0) / 4.0)

        engine_used = "scipy_hpss_spectral"
        stems: dict[str, np.ndarray] = {}

        if HAS_DEMUCS:
            try:
                separator = demucs.api.Separator()
                _, separated = separator.separate_audio_file(audio_path)
                for role in ("vocals", "drums", "bass", "other"):
                    if role in separated:
                        stems[role] = separated[role].cpu().numpy().astype(np.float32)
                if len(stems) == 4:
                    engine_used = "demucs"
            except Exception:
                stems.clear()

        if len(stems) < 4:
            # Fast, deterministic harmonic/percussive + frequency band separation
            if HAS_SCIPY and audio.shape[1] > 256:
                sos_bass = scipy_signal.butter(4, 200.0 / (0.5 * sr), btype="low", output="sos")
                bass = scipy_signal.sosfiltfilt(sos_bass, audio, axis=1).astype(np.float32)

                above_bass = audio - bass
                # Percussive / Harmonic separation via STFT median filtering
                drums_channels = []
                harmonic_channels = []
                for ch in range(2):
                    _, _, Zxx = scipy_signal.stft(above_bass[ch], fs=sr, nperseg=1024, noverlap=768)
                    mag = np.abs(Zxx)
                    h_med = median_filter(mag, size=(1, 15))
                    p_med = median_filter(mag, size=(15, 1))
                    eps = 1e-8
                    mask_p = (p_med ** 2) / (p_med ** 2 + h_med ** 2 + eps)
                    mask_h = 1.0 - mask_p
                    _, p_wav = scipy_signal.istft(Zxx * mask_p, fs=sr, nperseg=1024, noverlap=768)
                    _, h_wav = scipy_signal.istft(Zxx * mask_h, fs=sr, nperseg=1024, noverlap=768)
                    drums_channels.append(p_wav[: audio.shape[1]])
                    harmonic_channels.append(h_wav[: audio.shape[1]])

                target_len = min(audio.shape[1], len(drums_channels[0]))
                drums = np.stack([drums_channels[0][:target_len], drums_channels[1][:target_len]], axis=0).astype(np.float32)
                harm = np.stack([harmonic_channels[0][:target_len], harmonic_channels[1][:target_len]], axis=0).astype(np.float32)

                sos_vox = scipy_signal.butter(4, [260.0 / (0.5 * sr), 3800.0 / (0.5 * sr)], btype="band", output="sos")
                mid_harm = 0.5 * (harm[0] + harm[1])
                vox_mono = scipy_signal.sosfiltfilt(sos_vox, mid_harm).astype(np.float32)
                vocals = np.stack([vox_mono, vox_mono], axis=0) * 0.85
                other = (harm - vocals * 0.7).astype(np.float32)

                stems = {
                    "vocals": vocals,
                    "drums": drums,
                    "bass": bass[:, :target_len],
                    "other": other,
                }
            else:
                stems = {
                    "vocals": audio * 0.5,
                    "drums": audio * 0.5,
                    "bass": audio * 0.5,
                    "other": audio * 0.5,
                }

        colors = {
            "vocals": "#ec4899",
            "drums": "#ff7a00",
            "bass": "#00e5a8",
            "other": "#38bdf8",
        }
        result_stems: list[dict[str, Any]] = []
        for idx, role in enumerate(("vocals", "drums", "bass", "other")):
            out_wav = stem_dir / f"{role}.wav"
            save_audio_stereo(out_wav, stems[role], sample_rate=sr)
            rel_path = out_wav.relative_to(config.OUTPUTS_DIR).as_posix()
            result_stems.append(
                {
                    "id": f"stem_{run_id}_{role}",
                    "role": role.capitalize(),
                    "name": f"{role.capitalize()} Stem",
                    "track_index": idx + 4,
                    "start_bar": 0.0,
                    "duration_bars": round(duration_bars, 2),
                    "duration_seconds": round(duration_sec, 2),
                    "color": colors[role],
                    "audio_url": f"/api/outputs/{rel_path}",
                    "file_path": str(out_wav),
                    "waveform": compute_waveform_peaks(stems[role], num_points=64),
                }
            )

        return {
            "engine": engine_used,
            "source_file": audio_path.name,
            "duration_seconds": round(duration_sec, 2),
            "duration_bars": round(duration_bars, 2),
            "stems": result_stems,
        }


# ==============================================================================
# 5. Audio-to-MIDI Converter
# ==============================================================================
class AudioToMidiEngine:
    """Transcribes audio melodies/chords into quantized MIDI notes + .mid file."""

    @staticmethod
    def transcribe(
        audio_path: Path,
        output_dir: Path,
        bpm: float = 120.0,
    ) -> dict[str, Any]:
        trans_dir = output_dir / "transcribed"
        trans_dir.mkdir(parents=True, exist_ok=True)
        out_mid = trans_dir / f"transcribed_{uuid.uuid4().hex[:8]}.mid"

        audio, sr = load_audio_stereo(audio_path, target_sr=22050)
        mono = np.mean(audio, axis=0)
        sec_per_beat = 60.0 / max(40.0, min(250.0, bpm))
        notes_out: list[dict[str, Any]] = []
        engine_used = "librosa_yin"

        if HAS_LIBROSA and len(mono) > 1024:
            try:
                hop_length = 512
                f0 = librosa.yin(
                    mono,
                    fmin=librosa.note_to_hz("C2"),
                    fmax=librosa.note_to_hz("C6"),
                    sr=sr,
                    hop_length=hop_length,
                )
                rms = librosa.feature.rms(y=mono, hop_length=hop_length)[0]
                onset_frames = librosa.onset.onset_detect(
                    y=mono, sr=sr, hop_length=hop_length, backtrack=True
                )
                if len(onset_frames) == 0:
                    onset_frames = np.arange(0, len(f0), max(1, int(0.5 * sr / hop_length)))

                frame_times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop_length)
                rms_max = max(float(np.max(rms)), 1e-5)

                for i, start_frame in enumerate(onset_frames):
                    end_frame = (
                        int(onset_frames[i + 1])
                        if i + 1 < len(onset_frames)
                        else min(len(f0), int(start_frame) + int(0.5 * sr / hop_length))
                    )
                    seg_f0 = f0[start_frame:end_frame]
                    seg_rms = rms[start_frame:end_frame]
                    valid = seg_f0[np.isfinite(seg_f0) & (seg_f0 > 40.0)]
                    if len(valid) == 0:
                        continue
                    median_hz = float(np.median(valid))
                    midi_pitch = int(round(librosa.hz_to_midi(median_hz)))
                    midi_pitch = max(24, min(108, midi_pitch))
                    start_sec = float(frame_times[min(int(start_frame), len(frame_times) - 1)])
                    end_sec = float(frame_times[min(max(int(end_frame) - 1, int(start_frame)), len(frame_times) - 1)])
                    dur_sec = max(0.12, end_sec - start_sec)

                    # Quantize to 16th-note grid
                    start_beat = round((start_sec / sec_per_beat) * 4.0) / 4.0
                    dur_beat = max(0.25, round((dur_sec / sec_per_beat) * 4.0) / 4.0)
                    vel = int(max(45, min(120, (float(np.mean(seg_rms)) / rms_max) * 115.0)))

                    notes_out.append(
                        {
                            "id": f"a2m_{len(notes_out) + 1}",
                            "pitch": midi_pitch,
                            "start_beat": float(start_beat),
                            "duration_beat": float(dur_beat),
                            "velocity": vel,
                        }
                    )
            except Exception:
                notes_out.clear()

        if not notes_out:
            engine_used = "stft_peak_fallback"
            # Simple windowed FFT peak detector fallback
            step_samples = max(512, int(0.25 * sec_per_beat * sr))
            for idx in range(0, max(1, len(mono) - step_samples), step_samples):
                seg = mono[idx : idx + step_samples]
                if float(np.sqrt(np.mean(seg ** 2))) < 0.01:
                    continue
                spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
                freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
                mask = (freqs >= 65.0) & (freqs <= 1200.0)
                if not np.any(mask):
                    continue
                peak_freq = float(freqs[mask][int(np.argmax(spec[mask]))])
                pitch = max(36, min(96, int(round(69.0 + 12.0 * np.log2(peak_freq / 440.0)))))
                beat = round(((idx / sr) / sec_per_beat) * 4.0) / 4.0
                notes_out.append(
                    {
                        "id": f"a2m_{len(notes_out) + 1}",
                        "pitch": pitch,
                        "start_beat": float(beat),
                        "duration_beat": 0.5,
                        "velocity": 92,
                    }
                )

        # Write symusic Score at 480 TPQ
        tpq = 480
        score = symusic.Score(tpq)
        score.tempos.append(symusic.Tempo(0, float(bpm)))
        score.time_signatures.append(symusic.TimeSignature(0, 4, 4))
        track = symusic.Track(program=0, is_drum=False, name="Audio-to-MIDI Transcription")
        for note in notes_out:
            tick = max(0, int(round(note["start_beat"] * tpq)))
            dur = max(60, int(round(note["duration_beat"] * tpq)))
            track.notes.append(symusic.Note(tick, dur, int(note["pitch"]), int(note["velocity"])))
        track.notes.sort(key=lambda n: (n.time, n.pitch))
        score.tracks.append(track)
        score.dump_midi(str(out_mid))

        rel_mid = out_mid.relative_to(config.OUTPUTS_DIR).as_posix()
        return {
            "engine": engine_used,
            "midi_path": str(out_mid),
            "midi_url": f"/api/outputs/{rel_mid}",
            "bpm": bpm,
            "num_notes": len(notes_out),
            "notes": notes_out,
        }


# ==============================================================================
# 6. FL Studio Bridge (Virtual MIDI Port + Stems/MIDI Package Export)
# ==============================================================================
class FLStudioBridge:
    """Streams MIDI across channels 1-16 to FL Studio / loopMIDI and exports project packages."""

    VIRTUAL_FALLBACK_PORT = "FL Studio Virtual LoopMIDI (Simulated)"

    @classmethod
    def list_ports(cls) -> dict[str, Any]:
        hardware_ports: list[str] = []
        backend_status = "ready"
        error_detail: str | None = None

        if HAS_MIDO:
            try:
                hardware_ports = list(mido.get_output_names())
            except Exception as exc:
                backend_status = "virtual_fallback"
                error_detail = str(exc)
        else:
            backend_status = "mido_not_installed"

        ports = hardware_ports + [cls.VIRTUAL_FALLBACK_PORT]
        return {
            "ports": ports,
            "hardware_ports": hardware_ports,
            "recommended_port": hardware_ports[0] if hardware_ports else cls.VIRTUAL_FALLBACK_PORT,
            "status": backend_status,
            "detail": error_detail,
        }

    @classmethod
    def send_arrangement(
        cls,
        tracks: list[dict[str, Any]],
        bpm: float = 120.0,
        port_name: str | None = None,
    ) -> dict[str, Any]:
        """Send program changes and note events across MIDI channels 1-16."""
        target_port = port_name or cls.VIRTUAL_FALLBACK_PORT
        dispatched_events = 0
        channel_map: list[dict[str, Any]] = []
        used_simulated = target_port == cls.VIRTUAL_FALLBACK_PORT or not HAS_MIDO

        port_handle = None
        if not used_simulated:
            try:
                port_handle = mido.open_output(target_port)
            except Exception:
                used_simulated = True

        try:
            melodic_idx = 0
            for track in tracks:
                is_drum = bool(track.get("is_drum", False))
                if is_drum:
                    midi_ch = 9  # MIDI Channel 10 (0-indexed 9)
                else:
                    if melodic_idx == 9:
                        melodic_idx += 1
                    midi_ch = melodic_idx % 16
                    melodic_idx += 1

                program = 0 if is_drum else max(0, min(127, int(track.get("program", 0))))
                notes = track.get("notes", [])

                if port_handle is not None:
                    port_handle.send(mido.Message("program_change", channel=midi_ch, program=program))
                    for n in notes[:256]:
                        port_handle.send(
                            mido.Message(
                                "note_on",
                                channel=midi_ch,
                                note=max(0, min(127, int(n["pitch"]))),
                                velocity=max(1, min(127, int(n.get("velocity", 100)))),
                            )
                        )
                        port_handle.send(
                            mido.Message(
                                "note_off",
                                channel=midi_ch,
                                note=max(0, min(127, int(n["pitch"]))),
                                velocity=0,
                            )
                        )
                dispatched_events += len(notes) + 1
                channel_map.append(
                    {
                        "track_name": track.get("name", f"Track {midi_ch + 1}"),
                        "midi_channel": midi_ch + 1,
                        "program": program,
                        "is_drum": is_drum,
                        "notes_sent": len(notes),
                    }
                )
        finally:
            if port_handle is not None:
                port_handle.close()

        return {
            "port": target_port,
            "simulated": used_simulated,
            "bpm": bpm,
            "dispatched_events": dispatched_events,
            "channels": channel_map,
        }

    @classmethod
    def export_fl_package(
        cls,
        tracks: list[dict[str, Any]],
        bpm: float,
        bars: int,
        plugin_manager: VST3PluginManager,
        mastering_engine: MasteringFXEngine,
        target_dir: Path | None = None,
        render_stems: bool = True,
    ) -> dict[str, Any]:
        """Export multitrack .mid + per-channel .mid + rendered WAV stems + .zip bundle."""
        pkg_id = uuid.uuid4().hex[:8]
        out_root = target_dir if target_dir is not None else (config.OUTPUTS_DIR / f"fl_export_{pkg_id}")
        out_root.mkdir(parents=True, exist_ok=True)

        tpq = 480
        score = symusic.Score(tpq)
        score.tempos.append(symusic.Tempo(0, float(bpm)))
        score.time_signatures.append(symusic.TimeSignature(0, 4, 4))

        exported_files: list[str] = []
        total_beats = max(4.0, float(bars) * 4.0)
        master_mix: np.ndarray | None = None

        for idx, track_data in enumerate(tracks):
            is_drum = bool(track_data.get("is_drum", False))
            program = 0 if is_drum else max(0, min(127, int(track_data.get("program", 0))))
            track_name = str(track_data.get("name", f"Track_{idx + 1}"))
            safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in track_name).strip("_")

            sym_track = symusic.Track(program=program, is_drum=is_drum, name=track_name)
            for n in track_data.get("notes", []):
                tick = max(0, int(round(float(n["start_beat"]) * tpq)))
                dur = max(30, int(round(float(n["duration_beat"]) * tpq)))
                pitch = max(0, min(127, int(n["pitch"])))
                vel = max(1, min(127, int(n.get("velocity", 100))))
                sym_track.notes.append(symusic.Note(tick, dur, pitch, vel))
            sym_track.notes.sort(key=lambda x: (x.time, x.pitch))
            score.tracks.append(sym_track)

            # Per-channel MIDI file
            single_score = symusic.Score(tpq)
            single_score.tempos.append(symusic.Tempo(0, float(bpm)))
            single_score.time_signatures.append(symusic.TimeSignature(0, 4, 4))
            single_score.tracks.append(sym_track.copy())
            single_mid_path = out_root / f"{idx + 1:02d}_{safe_name}.mid"
            single_score.dump_midi(str(single_mid_path))
            exported_files.append(str(single_mid_path))

            if render_stems and not track_data.get("muted", False):
                stem_audio = plugin_manager.render_track_audio(track_data, bpm=bpm, total_beats=total_beats)
                ch_idx = int(track_data.get("mixer_channel", idx + 1))
                ch_fx = mastering_engine.channels.get(ch_idx, {}).get("fx")
                if ch_fx:
                    stem_audio = mastering_engine.apply_fx_chain(stem_audio, SAMPLE_RATE, ch_fx)
                stem_wav = out_root / f"{idx + 1:02d}_{safe_name}.wav"
                save_audio_stereo(stem_wav, stem_audio, sample_rate=SAMPLE_RATE)
                exported_files.append(str(stem_wav))
                master_mix = stem_audio if master_mix is None else (master_mix + stem_audio)

        multi_mid_path = out_root / "arrangement_multitrack.mid"
        score.dump_midi(str(multi_mid_path))
        exported_files.append(str(multi_mid_path))

        master_wav_url: str | None = None
        if render_stems and master_mix is not None:
            master_processed = mastering_engine.apply_fx_chain(
                master_mix, SAMPLE_RATE, asdict(mastering_engine.master_fx)
            )
            master_wav_path = out_root / "00_MASTER_MIX.wav"
            save_audio_stereo(master_wav_path, master_processed, sample_rate=SAMPLE_RATE)
            exported_files.append(str(master_wav_path))
            if master_wav_path.is_relative_to(config.OUTPUTS_DIR):
                master_wav_url = f"/api/outputs/{master_wav_path.relative_to(config.OUTPUTS_DIR).as_posix()}"

        zip_path = config.OUTPUTS_DIR / f"fl_studio_project_{pkg_id}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_str in exported_files:
                fpath = Path(file_str)
                zf.write(fpath, arcname=fpath.name)

        midi_url = (
            f"/api/outputs/{multi_mid_path.relative_to(config.OUTPUTS_DIR).as_posix()}"
            if multi_mid_path.is_relative_to(config.OUTPUTS_DIR)
            else None
        )
        zip_url = f"/api/outputs/{zip_path.relative_to(config.OUTPUTS_DIR).as_posix()}"

        return {
            "package_id": pkg_id,
            "export_dir": str(out_root),
            "multitrack_midi_path": str(multi_mid_path),
            "multitrack_midi_url": midi_url,
            "master_wav_url": master_wav_url,
            "zip_url": zip_url,
            "files_count": len(exported_files),
            "files": [Path(f).name for f in exported_files],
        }
