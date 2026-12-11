import type {
  BrowserItems,
  DawTrack,
  HealthInfo,
  MasteringMetrics,
  MixerChannel,
  TrainStatus,
  VST3Plugin,
} from "./types";

const API_BASE = "";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, init);
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`HTTP ${res.status}: ${errText}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: () => requestJson<HealthInfo>("/api/health"),

  getBrowserItems: () => requestJson<BrowserItems>("/api/browser/items"),

  loadMidiFile: (path: string) =>
    requestJson<{ bpm: number; bars: number; tracks: DawTrack[]; source_path: string }>(
      "/api/midi/load",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path }),
      }
    ),

  getVst3Plugins: () =>
    requestJson<{ plugins: VST3Plugin[]; default_paths: string[]; pedalboard_available: boolean }>(
      "/api/plugins/vst3"
    ),

  scanVst3Plugins: () =>
    requestJson<{ total: number; external_vst3_count: number; plugins: VST3Plugin[] }>(
      "/api/plugins/vst3/scan",
      { method: "POST" }
    ),

  assignPlugin: (payload: {
    target_type: "channel" | "mixer_slot";
    channel_id?: string;
    mixer_channel?: number;
    slot_index?: number;
    plugin_id: string | null;
    enabled?: boolean;
  }) =>
    requestJson<Record<string, unknown>>("/api/plugins/assign", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  generateArrangement: (payload: {
    mode: "from_scratch" | "continuation" | "inpaint";
    bars: number;
    bpm: number;
    temperature: number;
    top_p: number;
    top_k: number;
    key: string;
    scale: string;
    mood: string;
    checkpoint?: string;
    seed_midi_path?: string | null;
    seed_tracks?: DawTrack[];
    render_audio?: boolean;
  }) =>
    requestJson<{
      bpm: number;
      bars: number;
      tracks: DawTrack[];
      midi_url: string;
      audio_url: string | null;
      metrics: MasteringMetrics;
      metadata: Record<string, unknown>;
    }>("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  inpaintPianoRoll: (payload: {
    tracks: DawTrack[];
    channel_id: string;
    start_bar: number;
    end_bar: number;
    bpm: number;
    key: string;
    scale: string;
    mood: string;
    temperature: number;
    top_p: number;
  }) =>
    requestJson<{ start_bar: number; end_bar: number; tracks: DawTrack[] }>("/api/inpaint", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  getChordPresets: () =>
    requestJson<{ keys: string[]; scales: string[]; presets: unknown[] }>("/api/chords/presets"),

  generateChords: (payload: {
    key: string;
    scale: string;
    mood: string;
    bars: number;
    bpm: number;
    octave?: number;
  }) =>
    requestJson<{
      key: string;
      scale: string;
      scale_pitch_classes: number[];
      scale_note_names: string[];
      scale_midi_notes: number[];
      chords: { bar: number; name: string; roman: string; pitches: number[]; start_beat: number; duration_beat: number }[];
      chord_notes: DawTrack["notes"];
      bass_notes: DawTrack["notes"];
      lead_notes: DawTrack["notes"];
      drum_notes: DawTrack["notes"];
    }>("/api/chords/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  separateStems: (file: File | null, bpm: number, useDemo = false) => {
    const form = new FormData();
    if (file) form.append("file", file);
    form.append("bpm", String(bpm));
    form.append("use_demo_audio", String(useDemo || !file));
    return requestJson<{
      engine: string;
      duration_seconds: number;
      duration_bars: number;
      stems: {
        id: string;
        role: string;
        name: string;
        track_index: number;
        start_bar: number;
        duration_bars: number;
        color: string;
        audio_url: string;
        waveform: number[];
      }[];
    }>("/api/stems/separate", { method: "POST", body: form });
  },

  audioToMidi: (file: File | null, bpm: number, bars: number, useAsSeed: boolean, useDemo = false) => {
    const form = new FormData();
    if (file) form.append("file", file);
    form.append("bpm", String(bpm));
    form.append("bars", String(bars));
    form.append("use_as_seed", String(useAsSeed));
    form.append("use_demo_audio", String(useDemo || !file));
    return requestJson<{
      engine: string;
      midi_url: string;
      num_notes: number;
      notes: DawTrack["notes"];
      ai_arrangement: {
        bpm: number;
        bars: number;
        tracks: DawTrack[];
        midi_url: string;
      } | null;
    }>("/api/audio-to-midi", { method: "POST", body: form });
  },

  getMixerState: () =>
    requestJson<{ master_fx: Record<string, unknown>; channels: MixerChannel[] }>("/api/mixer/state"),

  updateMixerSlot: (payload: {
    channel_index: number;
    slot_index: number;
    plugin_id: string | null;
    enabled: boolean;
  }) =>
    requestJson<{ channel: MixerChannel }>("/api/mixer/fx", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  updateMastering: (payload: {
    channel_index: number;
    fx_params: Record<string, unknown>;
    tracks?: DawTrack[];
    bpm?: number;
    bars?: number;
    render_audio?: boolean;
  }) =>
    requestJson<{
      channel: MixerChannel;
      audio_url: string | null;
      metrics: MasteringMetrics;
    }>("/api/mixer/mastering", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  getFlPorts: () =>
    requestJson<{ ports: string[]; recommended_port: string; status: string }>("/api/fl-bridge/ports"),

  sendToFlBridge: (payload: { tracks: DawTrack[]; bpm: number; port_name?: string }) =>
    requestJson<{ port: string; simulated: boolean; dispatched_events: number }>("/api/fl-bridge/send", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  exportFlPackage: (payload: {
    tracks: DawTrack[];
    bpm: number;
    bars: number;
    target_dir?: string;
    render_stems: boolean;
  }) =>
    requestJson<{
      export_dir: string;
      multitrack_midi_url: string | null;
      master_wav_url: string | null;
      zip_url: string;
      files_count: number;
      files: string[];
    }>("/api/fl-bridge/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  startTraining: (payload: {
    prepare_dataset: boolean;
    epochs: number;
    batch_size: number;
    grad_accum_steps: number;
    lr: number;
    max_steps: number;
  }) =>
    requestJson<{ status: string; training: TrainStatus }>("/api/train/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  stopTraining: () => requestJson<{ status: string; training: TrainStatus }>("/api/train/stop", { method: "POST" }),

  getTrainingStatus: () => requestJson<TrainStatus>("/api/train/status"),
};

export function connectWebSocket(
  onMessage: (eventType: string, payload: Record<string, unknown>) => void
): WebSocket {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${window.location.host}/ws`);
  ws.onmessage = (evt) => {
    try {
      const parsed = JSON.parse(evt.data);
      if (parsed?.type) {
        onMessage(parsed.type, parsed.payload ?? {});
      }
    } catch {
      // ignore malformed messages
    }
  };
  return ws;
}
