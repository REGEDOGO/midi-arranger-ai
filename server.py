"""FastAPI + WebSocket backend server for midi-arranger-ai DAW."""

from __future__ import annotations

import asyncio
import importlib.util
import re
import shutil
import subprocess
import sys
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import symusic
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config
import daw_modules as dm

config.ensure_directories()
(config.OUTPUTS_DIR / "uploads").mkdir(parents=True, exist_ok=True)
(config.OUTPUTS_DIR / "stems").mkdir(parents=True, exist_ok=True)
(config.OUTPUTS_DIR / "transcribed").mkdir(parents=True, exist_ok=True)
(config.OUTPUTS_DIR / "renders").mkdir(parents=True, exist_ok=True)


def _load_generate_module():
    module_path = config.BASE_DIR / "3_generate.py"
    spec = importlib.util.spec_from_file_location("midi_arranger_generate", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_gen_mod = _load_generate_module()

plugin_manager = dm.VST3PluginManager()
mastering_engine = dm.MasteringFXEngine()


# ==============================================================================
# WebSocket Connection Manager & Background Training State
# ==============================================================================
class ConnectionManager:
    """Manages active WebSocket clients for real-time DAW telemetry and updates."""

    def __init__(self) -> None:
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        if not self.active_connections:
            return
        dead: list[WebSocket] = []
        message = {"type": event_type, "payload": payload}
        for conn in self.active_connections:
            try:
                await conn.send_json(message)
            except Exception:
                dead.append(conn)
        for conn in dead:
            self.disconnect(conn)


ws_manager = ConnectionManager()


class TrainingManager:
    """Manages background dataset prep + LlamaForCausalLM training subprocess."""

    def __init__(self) -> None:
        self.process: subprocess.Popen[str] | None = None
        self.running: bool = False
        self.stage: str = "idle"
        self.current_epoch: int = 0
        self.total_epochs: int = 0
        self.history: list[dict[str, Any]] = []
        self.logs: list[str] = []
        self.last_error: str | None = None
        self._task: asyncio.Task[None] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "stage": self.stage,
            "current_epoch": self.current_epoch,
            "total_epochs": self.total_epochs,
            "history": self.history[-50:],
            "logs": self.logs[-80:],
            "last_error": self.last_error,
        }


train_manager = TrainingManager()


# ==============================================================================
# Helpers: Score <-> DAW Tracks Conversion & Audio Rendering
# ==============================================================================
_ROLE_COLORS = {
    "drums": "#ff7a00",
    "bass": "#00e5a8",
    "chords": "#38bdf8",
    "lead": "#f59e0b",
    "other": "#a855f7",
}


def _classify_track_role(program: int, is_drum: bool) -> str:
    if is_drum:
        return "drums"
    if 32 <= program <= 39:
        return "bass"
    if program in set(range(0, 32)) | set(range(40, 56)) | set(range(88, 96)):
        return "chords"
    return "lead"


def _default_plugin_for_role(role: str) -> str:
    return {
        "drums": "builtin_synth_drums",
        "bass": "builtin_synth_808",
        "chords": "builtin_synth_keys",
        "lead": "builtin_synth_lead",
    }.get(role, "builtin_synth_lead")


def score_to_daw_tracks(score: symusic.Score, bars_hint: int = 8) -> dict[str, Any]:
    """Convert a symusic.Score into structured DAW tracks, notes, and 16-step grids."""
    tpq = max(1, int(score.tpq or 480))
    bpm = float(score.tempos[0].qpm) if len(score.tempos) > 0 else 120.0
    max_tick = max((n.end for tr in score.tracks for n in tr.notes), default=tpq * 4 * bars_hint)
    detected_bars = max(1, int(np.ceil(max_tick / (tpq * 4.0))))

    tracks_out: list[dict[str, Any]] = []
    melodic_channel = 1

    for idx, track in enumerate(score.tracks):
        if len(track.notes) == 0:
            continue
        is_drum = bool(track.is_drum)
        program = 0 if is_drum else int(track.program)
        role = _classify_track_role(program, is_drum)
        track_id = f"ch_{role}_{idx + 1}"

        if is_drum:
            midi_ch = 10
            mixer_ch = 1
        else:
            if melodic_channel == 10:
                melodic_channel += 1
            midi_ch = melodic_channel
            melodic_channel += 1
            mixer_ch = {"bass": 2, "chords": 3, "lead": 4}.get(role, min(16, idx + 1))

        notes_list: list[dict[str, Any]] = []
        steps_16 = [False] * 16
        for n_idx, note in enumerate(track.notes):
            start_beat = float(note.time) / tpq
            dur_beat = max(0.125, float(note.duration) / tpq)
            notes_list.append(
                {
                    "id": f"{track_id}_n{n_idx}",
                    "pitch": int(note.pitch),
                    "start_beat": round(start_beat, 4),
                    "duration_beat": round(dur_beat, 4),
                    "velocity": int(note.velocity),
                }
            )
            if start_beat < 4.0:
                step_idx = int(round(start_beat * 4.0)) % 16
                steps_16[step_idx] = True

        tracks_out.append(
            {
                "id": track_id,
                "name": track.name or config.get_gm_track_name(-1 if is_drum else program, is_drum=is_drum),
                "role": role,
                "program": -1 if is_drum else program,
                "is_drum": is_drum,
                "color": _ROLE_COLORS.get(role, "#ff7a00"),
                "mixer_channel": mixer_ch,
                "midi_channel": midi_ch,
                "volume": 0.85,
                "pan": 0.0,
                "muted": False,
                "solo": False,
                "vst3_plugin_id": plugin_manager.channel_instruments.get(
                    track_id, _default_plugin_for_role(role)
                ),
                "steps": steps_16,
                "notes": notes_list,
            }
        )

    return {
        "bpm": round(bpm, 2),
        "bars": max(bars_hint, detected_bars),
        "tracks": tracks_out,
    }


def tracks_to_symusic_score(tracks: list[dict[str, Any]], bpm: float = 120.0) -> symusic.Score:
    """Serialize DAW track JSON structures back into a symusic.Score at 480 TPQ."""
    tpq = 480
    score = symusic.Score(tpq)
    score.tempos.append(symusic.Tempo(0, float(bpm)))
    score.time_signatures.append(symusic.TimeSignature(0, 4, 4))

    for tr in tracks:
        is_drum = bool(tr.get("is_drum", False))
        program = 0 if is_drum else max(0, min(127, int(tr.get("program", 0))))
        sym_tr = symusic.Track(program=program, is_drum=is_drum, name=str(tr.get("name", "Track")))
        for n in tr.get("notes", []):
            tick = max(0, int(round(float(n["start_beat"]) * tpq)))
            dur = max(30, int(round(float(n["duration_beat"]) * tpq)))
            pitch = max(0, min(127, int(n["pitch"])))
            vel = max(1, min(127, int(n.get("velocity", 100))))
            sym_tr.notes.append(symusic.Note(tick, dur, pitch, vel))
        sym_tr.notes.sort(key=lambda x: (x.time, x.pitch))
        if len(sym_tr.notes) > 0:
            score.tracks.append(sym_tr)

    return score


def render_tracks_preview(
    tracks: list[dict[str, Any]],
    bpm: float,
    bars: int,
    prefix: str = "preview",
) -> tuple[str | None, dict[str, Any]]:
    """Render DAW tracks through VST3/Synth + MasteringFX and compute LUFS/Peak/Spectrum."""
    if not tracks:
        metrics = dm.MasteringFXEngine.measure_loudness_and_spectrum(
            np.zeros((2, 1024), dtype=np.float32),
            dm.SAMPLE_RATE,
            asdict(mastering_engine.master_fx),
        )
        return None, metrics

    total_beats = max(4.0, float(bars) * 4.0)
    any_solo = any(bool(t.get("solo", False)) for t in tracks)
    master_mix: np.ndarray | None = None

    for idx, tr in enumerate(tracks):
        if tr.get("muted", False):
            continue
        if any_solo and not tr.get("solo", False):
            continue
        ch_audio = plugin_manager.render_track_audio(tr, bpm=bpm, total_beats=total_beats)
        ch_idx = int(tr.get("mixer_channel", idx + 1))
        ch_state = mastering_engine.channels.get(ch_idx, {})
        if ch_state.get("muted", False):
            continue
        ch_vol = float(ch_state.get("volume", 0.85))
        ch_audio = ch_audio * ch_vol
        ch_fx = ch_state.get("fx")
        if ch_fx:
            ch_audio = mastering_engine.apply_fx_chain(ch_audio, dm.SAMPLE_RATE, ch_fx)

        master_mix = ch_audio if master_mix is None else (master_mix + ch_audio)

    if master_mix is None:
        master_mix = np.zeros((2, dm.SAMPLE_RATE), dtype=np.float32)

    master_vol = float(mastering_engine.channels[0].get("volume", 0.9))
    master_mix = master_mix * master_vol
    mastered = mastering_engine.apply_fx_chain(
        master_mix, dm.SAMPLE_RATE, asdict(mastering_engine.master_fx)
    )
    metrics = dm.MasteringFXEngine.measure_loudness_and_spectrum(
        mastered, dm.SAMPLE_RATE, asdict(mastering_engine.master_fx)
    )

    out_wav = config.OUTPUTS_DIR / "renders" / f"{prefix}_{uuid.uuid4().hex[:8]}.wav"
    dm.save_audio_stereo(out_wav, mastered, sample_rate=dm.SAMPLE_RATE)
    rel_url = f"/api/outputs/{out_wav.relative_to(config.OUTPUTS_DIR).as_posix()}"
    return rel_url, metrics


# Hold latest project tracks in server memory for quick stem/render/mastering demos
_latest_project_state: dict[str, Any] = {
    "bpm": 135.0,
    "bars": 8,
    "tracks": [],
}


# ==============================================================================
# Pydantic Request Models
# ==============================================================================
class GenerateRequest(BaseModel):
    mode: str = "from_scratch"  # from_scratch | continuation | inpaint
    bars: int = Field(default=8, ge=1, le=64)
    bpm: float = Field(default=135.0, ge=40.0, le=250.0)
    temperature: float = Field(default=0.9, ge=0.0, le=2.5)
    top_p: float = Field(default=0.92, ge=0.05, le=1.0)
    top_k: int = Field(default=50, ge=1, le=500)
    seed: int | None = None
    key: str = "C"
    scale: str = "Minor"
    mood: str = "Dark Trap"
    checkpoint: str = str(config.BEST_MODEL_DIR)
    seed_midi_path: str | None = None
    seed_tracks: list[dict[str, Any]] | None = None
    render_audio: bool = True


class InpaintRequest(BaseModel):
    tracks: list[dict[str, Any]]
    channel_id: str | None = None
    start_bar: int = Field(default=4, ge=0, le=63)
    end_bar: int = Field(default=8, ge=1, le=64)
    bpm: float = Field(default=135.0, ge=40.0, le=250.0)
    key: str = "C"
    scale: str = "Minor"
    mood: str = "Dark Trap"
    temperature: float = Field(default=0.9, ge=0.0, le=2.5)
    top_p: float = Field(default=0.92, ge=0.05, le=1.0)
    seed: int | None = None


class PluginAssignRequest(BaseModel):
    target_type: str = "channel"  # channel | mixer_slot
    channel_id: str | None = None
    mixer_channel: int = 0
    slot_index: int = 0
    plugin_id: str | None = None
    enabled: bool = True


class ChordGenerateRequest(BaseModel):
    key: str = "C"
    scale: str = "Minor"
    mood: str = "Dark Trap"
    bars: int = Field(default=4, ge=1, le=32)
    bpm: float = Field(default=135.0, ge=40.0, le=250.0)
    octave: int = Field(default=4, ge=2, le=6)


class MasteringRequest(BaseModel):
    channel_index: int = Field(default=0, ge=0, le=16)
    fx_params: dict[str, Any] = Field(default_factory=dict)
    tracks: list[dict[str, Any]] | None = None
    bpm: float | None = None
    bars: int | None = None
    render_audio: bool = True


class MixerSlotRequest(BaseModel):
    channel_index: int = Field(default=0, ge=0, le=16)
    slot_index: int = Field(default=0, ge=0, le=7)
    plugin_id: str | None = None
    enabled: bool = True


class FLBridgeSendRequest(BaseModel):
    tracks: list[dict[str, Any]]
    bpm: float = 135.0
    port_name: str | None = None


class FLBridgeExportRequest(BaseModel):
    tracks: list[dict[str, Any]] | None = None
    bpm: float = 135.0
    bars: int = 8
    target_dir: str | None = None
    render_stems: bool = True


class TrainStartRequest(BaseModel):
    prepare_dataset: bool = False
    epochs: int = Field(default=5, ge=1, le=200)
    batch_size: int = Field(default=4, ge=1, le=64)
    grad_accum_steps: int = Field(default=2, ge=1, le=32)
    lr: float = Field(default=3e-4, gt=0.0)
    max_steps: int = Field(default=0, ge=0)


class MidiLoadRequest(BaseModel):
    path: str


# ==============================================================================
# Lifespan & FastAPI App Initialization
# ==============================================================================
async def _telemetry_loop() -> None:
    while True:
        await asyncio.sleep(2.5)
        if ws_manager.active_connections:
            cpu_pct = float(dm.psutil.cpu_percent()) if dm.HAS_PSUTIL else 12.0
            ram_pct = float(dm.psutil.virtual_memory().percent) if dm.HAS_PSUTIL else 34.0
            await ws_manager.broadcast(
                "telemetry",
                {
                    "cpu_percent": round(cpu_pct, 1),
                    "ram_percent": round(ram_pct, 1),
                    "training": train_manager.running,
                },
            )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(_telemetry_loop())
    try:
        yield
    finally:
        task.cancel()
        if train_manager.process is not None and train_manager.running:
            train_manager.process.terminate()


app = FastAPI(
    title="MIDI Arranger AI — FL Studio DAW Backend",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/api/outputs", StaticFiles(directory=str(config.OUTPUTS_DIR)), name="outputs")


# ==============================================================================
# Health & Browser Endpoints
# ==============================================================================
@app.get("/api/health")
async def get_health() -> dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
    )
    checkpoints: list[str] = []
    if config.CHECKPOINTS_DIR.exists():
        for d in sorted(config.CHECKPOINTS_DIR.iterdir()):
            if d.is_dir() and (d / "config.json").is_file():
                checkpoints.append(d.name)

    cpu_pct = float(dm.psutil.cpu_percent()) if dm.HAS_PSUTIL else 0.0
    ram_pct = float(dm.psutil.virtual_memory().percent) if dm.HAS_PSUTIL else 0.0

    return {
        "status": "ok",
        "device": device,
        "cuda_available": torch.cuda.is_available(),
        "cpu_percent": round(cpu_pct, 1),
        "ram_percent": round(ram_pct, 1),
        "capabilities": dm.get_capabilities(),
        "checkpoints": checkpoints,
        "has_trained_model": len(checkpoints) > 0,
        "vst3_plugins_count": len(plugin_manager.plugins),
        "midi_ports": dm.FLStudioBridge.list_ports(),
    }


@app.get("/api/browser/items")
async def get_browser_items() -> dict[str, Any]:
    midi_files: list[dict[str, Any]] = []
    for folder, source in ((config.RAW_MIDI_DIR, "raw_midi"), (config.OUTPUTS_DIR, "outputs")):
        if folder.exists():
            for p in sorted(folder.rglob("*")):
                if p.is_file() and p.suffix.lower() in {".mid", ".midi"}:
                    midi_files.append(
                        {
                            "name": p.name,
                            "source": source,
                            "path": str(p),
                            "size_kb": round(p.stat().st_size / 1024.0, 1),
                        }
                    )

    checkpoints: list[dict[str, Any]] = []
    if config.CHECKPOINTS_DIR.exists():
        for d in sorted(config.CHECKPOINTS_DIR.iterdir()):
            if d.is_dir() and (d / "config.json").is_file():
                checkpoints.append({"name": d.name, "path": str(d)})

    return {
        "midi_files": midi_files[:100],
        "chord_presets": dm.ChordScaleAssistant.get_presets(),
        "plugins": plugin_manager.list_plugins(),
        "checkpoints": checkpoints,
    }


@app.post("/api/midi/load")
async def load_midi_file(req: MidiLoadRequest) -> dict[str, Any]:
    midi_path = Path(req.path)
    if not midi_path.is_file():
        raise HTTPException(status_code=404, detail=f"MIDI file not found: {req.path}")
    score = symusic.Score(str(midi_path))
    parsed = score_to_daw_tracks(score)
    _latest_project_state["bpm"] = parsed["bpm"]
    _latest_project_state["bars"] = parsed["bars"]
    _latest_project_state["tracks"] = parsed["tracks"]
    return {**parsed, "source_path": str(midi_path)}


# ==============================================================================
# VST3 Plugins Endpoints
# ==============================================================================
@app.get("/api/plugins/vst3")
async def list_vst3_plugins() -> dict[str, Any]:
    return {
        "plugins": plugin_manager.list_plugins(),
        "default_paths": [str(p) for p in plugin_manager.get_default_vst3_paths()],
        "channel_assignments": plugin_manager.channel_instruments,
        "pedalboard_available": dm.HAS_PEDALBOARD,
    }


@app.post("/api/plugins/vst3/scan")
async def scan_vst3_plugins(extra_paths: list[str] | None = None) -> dict[str, Any]:
    result = plugin_manager.scan_plugins(extra_paths=extra_paths)
    await ws_manager.broadcast("plugins_scanned", {"total": result["total"]})
    return result


@app.post("/api/plugins/assign")
async def assign_plugin(req: PluginAssignRequest) -> dict[str, Any]:
    if req.target_type == "mixer_slot":
        updated = mastering_engine.update_channel_slot(
            channel_index=req.mixer_channel,
            slot_index=req.slot_index,
            plugin_id=req.plugin_id,
            enabled=req.enabled,
        )
        return {"target": "mixer_slot", "channel": updated}

    if not req.channel_id or not req.plugin_id:
        raise HTTPException(status_code=400, detail="channel_id and plugin_id are required.")
    res = plugin_manager.assign_instrument(req.channel_id, req.plugin_id)
    return {"target": "channel", **res}


# ==============================================================================
# AI Generation & Piano Roll Inpainting Endpoints
# ==============================================================================
@app.post("/api/generate")
async def api_generate(req: GenerateRequest) -> dict[str, Any]:
    gen_id = uuid.uuid4().hex[:8]
    out_mid = config.OUTPUTS_DIR / f"daw_gen_{gen_id}.mid"

    temp_seed_mid: Path | None = None
    seed_arg: Path | None = Path(req.seed_midi_path) if req.seed_midi_path else None

    if req.mode in {"continuation", "inpaint"} and req.seed_tracks:
        temp_seed_mid = config.OUTPUTS_DIR / f"temp_seed_{gen_id}.mid"
        seed_score = tracks_to_symusic_score(req.seed_tracks, bpm=req.bpm)
        seed_score.dump_midi(str(temp_seed_mid))
        seed_arg = temp_seed_mid

    try:
        out_path, meta = await asyncio.to_thread(
            _gen_mod.generate_arrangement,
            bars=req.bars,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            seed_midi=seed_arg,
            output_path=out_mid,
            checkpoint_dir=Path(req.checkpoint),
            seed=req.seed,
            allow_untrained_fallback=True,
            bpm=req.bpm,
            root_key=req.key,
            scale_name=req.scale,
            mood=req.mood,
        )
    finally:
        if temp_seed_mid is not None and temp_seed_mid.exists():
            temp_seed_mid.unlink(missing_ok=True)

    score = symusic.Score(str(out_path))
    daw_data = score_to_daw_tracks(score, bars_hint=req.bars)
    daw_data["bpm"] = req.bpm

    audio_url: str | None = None
    metrics: dict[str, Any] = {}
    if req.render_audio:
        audio_url, metrics = await asyncio.to_thread(
            render_tracks_preview,
            daw_data["tracks"],
            req.bpm,
            daw_data["bars"],
            f"gen_{gen_id}",
        )

    _latest_project_state["bpm"] = daw_data["bpm"]
    _latest_project_state["bars"] = daw_data["bars"]
    _latest_project_state["tracks"] = daw_data["tracks"]

    rel_mid = out_path.relative_to(config.OUTPUTS_DIR).as_posix()
    result = {
        "mode": req.mode,
        "midi_path": str(out_path),
        "midi_url": f"/api/outputs/{rel_mid}",
        "audio_url": audio_url,
        "metadata": meta,
        "metrics": metrics,
        **daw_data,
    }
    await ws_manager.broadcast("generation_complete", {"mode": req.mode, "bars": daw_data["bars"]})
    return result


@app.post("/api/inpaint")
async def api_inpaint(req: InpaintRequest) -> dict[str, Any]:
    """Complete or generate variations inside [start_bar, end_bar) for Piano Roll."""
    start_bar = max(0, req.start_bar)
    end_bar = max(start_bar + 1, req.end_bar)
    span_bars = end_bar - start_bar
    start_beat = start_bar * 4.0
    end_beat = end_bar * 4.0

    # Build seed MIDI from existing notes before start_bar if available
    gen_id = uuid.uuid4().hex[:8]
    pre_tracks: list[dict[str, Any]] = []
    for tr in req.tracks:
        pre_notes = [n for n in tr.get("notes", []) if float(n["start_beat"]) < start_beat]
        if pre_notes:
            pre_tracks.append({**tr, "notes": pre_notes})

    temp_seed: Path | None = None
    if pre_tracks:
        temp_seed = config.OUTPUTS_DIR / f"temp_inpaint_{gen_id}.mid"
        tracks_to_symusic_score(pre_tracks, bpm=req.bpm).dump_midi(str(temp_seed))

    out_mid = config.OUTPUTS_DIR / f"inpaint_{gen_id}.mid"
    try:
        out_path, meta = await asyncio.to_thread(
            _gen_mod.generate_arrangement,
            bars=span_bars,
            temperature=req.temperature,
            top_p=req.top_p,
            seed_midi=temp_seed,
            output_path=out_mid,
            seed=req.seed,
            allow_untrained_fallback=True,
            bpm=req.bpm,
            root_key=req.key,
            scale_name=req.scale,
            mood=req.mood,
        )
    finally:
        if temp_seed is not None and temp_seed.exists():
            temp_seed.unlink(missing_ok=True)

    # Also build scale-locked musical fallback in case decoded continuation stops early
    prog_data = dm.ChordScaleAssistant.generate_progression(
        key=req.key,
        scale_name=req.scale,
        mood=req.mood,
        bars=span_bars,
        bpm=req.bpm,
    )
    gen_score = symusic.Score(str(out_path))
    gen_daw = score_to_daw_tracks(gen_score, bars_hint=span_bars)
    gen_by_role = {t["role"]: t["notes"] for t in gen_daw["tracks"]}

    role_fallback = {
        "drums": prog_data["drum_notes"],
        "bass": prog_data["bass_notes"],
        "chords": prog_data["chord_notes"],
        "lead": prog_data["lead_notes"],
    }

    updated_tracks: list[dict[str, Any]] = []
    for tr in req.tracks:
        if req.channel_id and req.channel_id != "all" and tr.get("id") != req.channel_id:
            updated_tracks.append(tr)
            continue

        kept_notes = [
            n for n in tr.get("notes", [])
            if float(n["start_beat"]) < start_beat or float(n["start_beat"]) >= end_beat
        ]
        role = tr.get("role") or _classify_track_role(int(tr.get("program", 0)), bool(tr.get("is_drum", False)))
        candidate_notes = gen_by_role.get(role) or role_fallback.get(role, prog_data["lead_notes"])

        # Shift candidate notes into [start_beat, end_beat)
        inpainted_notes: list[dict[str, Any]] = []
        for idx, n in enumerate(candidate_notes):
            rel_beat = float(n["start_beat"]) % (span_bars * 4.0)
            abs_beat = start_beat + rel_beat
            if start_beat <= abs_beat < end_beat:
                inpainted_notes.append(
                    {
                        "id": f"inp_{gen_id}_{tr['id']}_{idx}",
                        "pitch": int(n["pitch"]),
                        "start_beat": round(abs_beat, 4),
                        "duration_beat": float(n["duration_beat"]),
                        "velocity": int(n.get("velocity", 96)),
                    }
                )
        combined = sorted(kept_notes + inpainted_notes, key=lambda x: (x["start_beat"], x["pitch"]))
        updated_tracks.append({**tr, "notes": combined})

    _latest_project_state["tracks"] = updated_tracks
    return {
        "start_bar": start_bar,
        "end_bar": end_bar,
        "tracks": updated_tracks,
        "metadata": meta,
    }


# ==============================================================================
# Smart Chord & Scale Assistant Endpoints
# ==============================================================================
@app.get("/api/chords/presets")
async def get_chord_presets() -> dict[str, Any]:
    return {
        "keys": dm.ChordScaleAssistant.KEYS,
        "scales": list(dm.ChordScaleAssistant.SCALES.keys()),
        "presets": dm.ChordScaleAssistant.get_presets(),
    }


@app.post("/api/chords/generate")
async def generate_chords(req: ChordGenerateRequest) -> dict[str, Any]:
    result = dm.ChordScaleAssistant.generate_progression(
        key=req.key,
        scale_name=req.scale,
        mood=req.mood,
        bars=req.bars,
        bpm=req.bpm,
        octave=req.octave,
    )
    return result


# ==============================================================================
# AI Stem Separator & Audio-to-MIDI Endpoints
# ==============================================================================
@app.post("/api/stems/separate")
async def separate_stems(
    file: UploadFile | None = File(None),
    use_demo_audio: bool = Form(False),
    bpm: float = Form(135.0),
) -> dict[str, Any]:
    upload_path: Path | None = None
    if file is not None and file.filename:
        safe_name = Path(file.filename).name
        upload_path = config.OUTPUTS_DIR / "uploads" / f"{uuid.uuid4().hex[:8]}_{safe_name}"
        with upload_path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
    elif use_demo_audio or True:
        # Render current tracks or generate a quick 4-bar multitrack demo WAV to separate
        tracks = _latest_project_state.get("tracks") or []
        if not tracks:
            prog = dm.ChordScaleAssistant.generate_progression(bars=4, bpm=bpm)
            tracks = [
                {"id": "demo_drums", "name": "Drums", "is_drum": True, "program": 0, "notes": prog["drum_notes"], "volume": 0.9, "pan": 0.0},
                {"id": "demo_bass", "name": "Bass", "is_drum": False, "program": 38, "notes": prog["bass_notes"], "volume": 0.85, "pan": 0.0},
                {"id": "demo_chords", "name": "Chords", "is_drum": False, "program": 0, "notes": prog["chord_notes"], "volume": 0.8, "pan": 0.0},
                {"id": "demo_lead", "name": "Lead", "is_drum": False, "program": 80, "notes": prog["lead_notes"], "volume": 0.8, "pan": 0.0},
            ]
        audio_url, _ = await asyncio.to_thread(render_tracks_preview, tracks, bpm, 4, "stem_src")
        if not audio_url:
            raise HTTPException(status_code=400, detail="Could not create source audio for stem separation.")
        rel = audio_url.replace("/api/outputs/", "")
        upload_path = config.OUTPUTS_DIR / rel

    result = await asyncio.to_thread(
        dm.StemSeparatorEngine.separate,
        audio_path=upload_path,
        output_dir=config.OUTPUTS_DIR,
        bpm=bpm,
    )
    await ws_manager.broadcast("stems_ready", {"count": len(result["stems"])})
    return result


@app.post("/api/audio-to-midi")
async def audio_to_midi(
    file: UploadFile | None = File(None),
    use_demo_audio: bool = Form(False),
    use_as_seed: bool = Form(False),
    bpm: float = Form(120.0),
    bars: int = Form(8),
) -> dict[str, Any]:
    audio_path: Path | None = None
    if file is not None and file.filename:
        safe_name = Path(file.filename).name
        audio_path = config.OUTPUTS_DIR / "uploads" / f"{uuid.uuid4().hex[:8]}_{safe_name}"
        with audio_path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
    elif use_demo_audio or True:
        # Synthesize a crisp melodic line WAV so Audio-to-MIDI works standalone even without a file upload
        demo_wav = config.OUTPUTS_DIR / "uploads" / f"demo_melody_{uuid.uuid4().hex[:6]}.wav"
        prog = dm.ChordScaleAssistant.generate_progression(key="C", scale_name="Minor", mood="Pop", bars=2, bpm=bpm)
        melody_track = {
            "id": "demo_melody",
            "name": "Lead",
            "is_drum": False,
            "program": 80,
            "notes": prog["lead_notes"],
            "volume": 0.9,
            "pan": 0.0,
        }
        audio_arr = plugin_manager.render_track_audio(melody_track, bpm=bpm, total_beats=8.0)
        dm.save_audio_stereo(demo_wav, audio_arr, sample_rate=dm.SAMPLE_RATE)
        audio_path = demo_wav

    transcribed = await asyncio.to_thread(
        dm.AudioToMidiEngine.transcribe,
        audio_path=audio_path,
        output_dir=config.OUTPUTS_DIR,
        bpm=bpm,
    )

    ai_arrangement: dict[str, Any] | None = None
    if use_as_seed:
        out_mid = config.OUTPUTS_DIR / f"seeded_from_audio_{uuid.uuid4().hex[:8]}.mid"
        out_path, meta = await asyncio.to_thread(
            _gen_mod.generate_arrangement,
            bars=bars,
            seed_midi=Path(transcribed["midi_path"]),
            output_path=out_mid,
            allow_untrained_fallback=True,
            bpm=bpm,
        )
        score = symusic.Score(str(out_path))
        daw_data = score_to_daw_tracks(score, bars_hint=bars)
        rel_mid = out_path.relative_to(config.OUTPUTS_DIR).as_posix()
        ai_arrangement = {
            "midi_url": f"/api/outputs/{rel_mid}",
            "metadata": meta,
            **daw_data,
        }

    return {
        **transcribed,
        "ai_arrangement": ai_arrangement,
    }


# ==============================================================================
# Mixer & Mastering FX Rack Endpoints
# ==============================================================================
@app.get("/api/mixer/state")
async def get_mixer_state() -> dict[str, Any]:
    return mastering_engine.get_state()


@app.post("/api/mixer/fx")
async def update_mixer_slot(req: MixerSlotRequest) -> dict[str, Any]:
    updated = mastering_engine.update_channel_slot(
        channel_index=req.channel_index,
        slot_index=req.slot_index,
        plugin_id=req.plugin_id,
        enabled=req.enabled,
    )
    await ws_manager.broadcast("mixer_update", {"channel_index": req.channel_index})
    return {"channel": updated, "mixer_state": mastering_engine.get_state()}


@app.post("/api/mixer/mastering")
async def update_mastering(req: MasteringRequest) -> dict[str, Any]:
    updated_ch = mastering_engine.update_fx_params(req.channel_index, req.fx_params)
    tracks = req.tracks if req.tracks is not None else _latest_project_state.get("tracks", [])
    bpm = req.bpm if req.bpm is not None else float(_latest_project_state.get("bpm", 135.0))
    bars = req.bars if req.bars is not None else int(_latest_project_state.get("bars", 8))

    audio_url: str | None = None
    if req.render_audio and tracks:
        audio_url, metrics = await asyncio.to_thread(
            render_tracks_preview, tracks, bpm, bars, "mastered"
        )
    else:
        # Compute EQ curve & baseline loudness even when no audio buffer is rendered
        metrics = dm.MasteringFXEngine.measure_loudness_and_spectrum(
            np.zeros((2, 1024), dtype=np.float32),
            dm.SAMPLE_RATE,
            updated_ch["fx"],
        )

    await ws_manager.broadcast("mixer_update", {"channel_index": req.channel_index, "metrics": metrics})
    return {
        "channel": updated_ch,
        "master_fx": asdict(mastering_engine.master_fx),
        "audio_url": audio_url,
        "metrics": metrics,
    }


# ==============================================================================
# FL Studio Bridge Endpoints
# ==============================================================================
@app.get("/api/fl-bridge/ports")
async def fl_bridge_ports() -> dict[str, Any]:
    return dm.FLStudioBridge.list_ports()


@app.post("/api/fl-bridge/send")
async def fl_bridge_send(req: FLBridgeSendRequest) -> dict[str, Any]:
    result = await asyncio.to_thread(
        dm.FLStudioBridge.send_arrangement,
        tracks=req.tracks,
        bpm=req.bpm,
        port_name=req.port_name,
    )
    await ws_manager.broadcast("midi_bridge_event", result)
    return result


@app.post("/api/fl-bridge/export")
async def fl_bridge_export(req: FLBridgeExportRequest) -> dict[str, Any]:
    tracks = req.tracks if req.tracks else _latest_project_state.get("tracks", [])
    if not tracks:
        prog = dm.ChordScaleAssistant.generate_progression(bars=req.bars, bpm=req.bpm)
        tracks = [
            {"id": "exp_drums", "name": "Drums (Channel 10)", "is_drum": True, "program": 0, "notes": prog["drum_notes"], "mixer_channel": 1},
            {"id": "exp_bass", "name": "Electric Bass (GM 33)", "is_drum": False, "program": 33, "notes": prog["bass_notes"], "mixer_channel": 2},
            {"id": "exp_chords", "name": "Piano Chords (GM 0)", "is_drum": False, "program": 0, "notes": prog["chord_notes"], "mixer_channel": 3},
            {"id": "exp_lead", "name": "Synth Lead (GM 80)", "is_drum": False, "program": 80, "notes": prog["lead_notes"], "mixer_channel": 4},
        ]

    target_path = Path(req.target_dir) if req.target_dir else None
    result = await asyncio.to_thread(
        dm.FLStudioBridge.export_fl_package,
        tracks=tracks,
        bpm=req.bpm,
        bars=req.bars,
        plugin_manager=plugin_manager,
        mastering_engine=mastering_engine,
        target_dir=target_path,
        render_stems=req.render_stems,
    )
    return result


# ==============================================================================
# Training Monitor & Background Runner Endpoints
# ==============================================================================
async def _run_training_pipeline(req: TrainStartRequest) -> None:
    train_manager.running = True
    train_manager.last_error = None
    train_manager.history.clear()
    train_manager.logs.clear()
    train_manager.current_epoch = 0
    train_manager.total_epochs = req.epochs
    python_exe = sys.executable

    try:
        commands: list[tuple[str, list[str]]] = []
        if req.prepare_dataset or not config.DATASET_PATH.is_file():
            commands.append(("preparing_dataset", [python_exe, str(config.BASE_DIR / "1_prepare_dataset.py")]))

        train_cmd = [
            python_exe,
            str(config.BASE_DIR / "2_train.py"),
            "--epochs",
            str(req.epochs),
            "--batch_size",
            str(req.batch_size),
            "--grad_accum_steps",
            str(req.grad_accum_steps),
            "--lr",
            str(req.lr),
        ]
        if req.max_steps > 0:
            train_cmd.extend(["--max_steps", str(req.max_steps)])
        commands.append(("training", train_cmd))

        epoch_re = re.compile(
            r"Epoch\s+(\d+)/(\d+)\s+\|\s+step=(\d+)\s+\|\s+train_loss=([0-9.]+)\s+\|\s+val_loss=([0-9.]+)"
        )

        for stage_name, cmd in commands:
            if not train_manager.running:
                break
            train_manager.stage = stage_name
            await ws_manager.broadcast("train_progress", train_manager.to_dict())

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(config.BASE_DIR),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            train_manager.process = proc  # type: ignore[assignment]
            assert proc.stdout is not None
            async for raw_line in proc.stdout:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                train_manager.logs.append(line)
                match = epoch_re.search(line)
                if match:
                    ep, tot, step, t_loss, v_loss = match.groups()
                    train_manager.current_epoch = int(ep)
                    train_manager.total_epochs = int(tot)
                    train_manager.history.append(
                        {
                            "epoch": int(ep),
                            "step": int(step),
                            "train_loss": float(t_loss),
                            "val_loss": float(v_loss),
                        }
                    )
                await ws_manager.broadcast("train_progress", train_manager.to_dict())

            rc = await proc.wait()
            if rc != 0:
                raise RuntimeError(f"Stage '{stage_name}' exited with code {rc}.")

        train_manager.stage = "completed"
    except Exception as exc:
        train_manager.stage = "error"
        train_manager.last_error = str(exc)
    finally:
        train_manager.running = False
        train_manager.process = None
        await ws_manager.broadcast("train_progress", train_manager.to_dict())


@app.post("/api/train/start")
async def start_training(req: TrainStartRequest) -> dict[str, Any]:
    if train_manager.running:
        raise HTTPException(status_code=409, detail="Training is already running.")
    train_manager._task = asyncio.create_task(_run_training_pipeline(req))
    return {"status": "started", "training": train_manager.to_dict()}


@app.post("/api/train/stop")
async def stop_training() -> dict[str, Any]:
    if train_manager.process is not None:
        try:
            train_manager.process.terminate()
        except Exception:
            pass
    train_manager.running = False
    train_manager.stage = "stopped"
    return {"status": "stopped", "training": train_manager.to_dict()}


@app.get("/api/train/status")
async def get_training_status() -> dict[str, Any]:
    return train_manager.to_dict()


# ==============================================================================
# WebSocket Endpoint
# ==============================================================================
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await ws_manager.connect(websocket)
    try:
        await websocket.send_json({"type": "connected", "payload": {"status": "ok"}})
        while True:
            msg = await websocket.receive_json()
            msg_type = msg.get("type")
            if msg_type == "ping":
                await websocket.send_json({"type": "pong", "payload": {}})
            elif msg_type == "transport":
                await ws_manager.broadcast("transport", msg.get("payload", {}))
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception:
        ws_manager.disconnect(websocket)


# ==============================================================================
# Serve Built Frontend SPA (when frontend/dist exists)
# ==============================================================================
FRONTEND_DIST = config.BASE_DIR / "frontend" / "dist"


@app.get("/{full_path:path}")
async def serve_frontend_spa(full_path: str):
    """Serve Vite React production build if present, falling back cleanly."""
    if full_path.startswith("api/") or full_path == "ws":
        raise HTTPException(status_code=404, detail="Endpoint not found")
    if FRONTEND_DIST.exists():
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        index_html = FRONTEND_DIST / "index.html"
        if index_html.is_file():
            return FileResponse(index_html)
    return {
        "name": "midi-arranger-ai DAW Backend",
        "docs": "/docs",
        "health": "/api/health",
        "frontend_note": "Run 'cd frontend && npm run dev' (or 'npm run build') to view the FL Studio DAW UI.",
    }
