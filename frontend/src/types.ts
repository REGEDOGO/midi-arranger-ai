export interface MidiNote {
  id: string;
  pitch: number;
  start_beat: number;
  duration_beat: number;
  velocity: number;
}

export interface DawTrack {
  id: string;
  name: string;
  role: "drums" | "bass" | "chords" | "lead" | "other" | string;
  program: number;
  is_drum: boolean;
  color: string;
  mixer_channel: number;
  midi_channel: number;
  volume: number;
  pan: number;
  muted: boolean;
  solo: boolean;
  vst3_plugin_id: string;
  steps: boolean[];
  notes: MidiNote[];
}

export interface PlaylistClip {
  id: string;
  name: string;
  track_index: number;
  start_bar: number;
  duration_bars: number;
  color: string;
  kind: "pattern" | "stem";
  channel_id?: string;
  audio_url?: string;
  waveform?: number[];
}

export interface SongSection {
  id: string;
  label: "Intro" | "Verse" | "Hook" | "Bridge" | "Outro" | string;
  start_bar: number;
  end_bar: number;
  color: string;
}

export interface VST3PluginParam {
  name: string;
  label: string;
  min: number;
  max: number;
  default: number;
  value: number;
  unit: string;
}

export interface VST3Plugin {
  id: string;
  name: string;
  vendor: string;
  format: string;
  category: "instrument" | "effect" | string;
  path: string;
  is_external: boolean;
  parameters: VST3PluginParam[];
}

export interface MasteringFXConfig {
  eq_low_db: number;
  eq_lowmid_db: number;
  eq_highmid_db: number;
  eq_high_db: number;
  comp_threshold_db: number;
  comp_ratio: number;
  comp_attack_ms: number;
  comp_release_ms: number;
  sat_drive_db: number;
  stereo_width: number;
  reverb_room: number;
  reverb_wet: number;
  delay_seconds: number;
  delay_feedback: number;
  delay_mix: number;
  limiter_threshold_db: number;
  limiter_gain_db: number;
  enabled: boolean;
}

export interface MixerSlot {
  slot: number;
  plugin_id: string | null;
  enabled: boolean;
}

export interface MixerChannel {
  index: number;
  name: string;
  volume: number;
  pan: number;
  muted: boolean;
  solo: boolean;
  fx: MasteringFXConfig;
  slots: MixerSlot[];
}

export interface MasteringMetrics {
  lufs: number;
  peak_db: number;
  rms_db: number;
  spectrum: number[];
  eq_curve: { freq: number; db: number }[];
}

export interface ChordPreset {
  id: string;
  name: string;
  default_scale: string;
  romans: string[];
  seventh: boolean;
  bpm_range: [number, number];
  description: string;
}

export interface BrowserItems {
  midi_files: { name: string; source: string; path: string; size_kb: number }[];
  chord_presets: ChordPreset[];
  plugins: VST3Plugin[];
  checkpoints: { name: string; path: string }[];
}

export interface TrainHistoryEntry {
  epoch: number;
  step: number;
  train_loss: number;
  val_loss: number;
}

export interface TrainStatus {
  running: boolean;
  stage: string;
  current_epoch: number;
  total_epochs: number;
  history: TrainHistoryEntry[];
  logs: string[];
  last_error: string | null;
}

export interface HealthInfo {
  status: string;
  device: string;
  cuda_available: boolean;
  cpu_percent: number;
  ram_percent: number;
  capabilities: Record<string, boolean>;
  checkpoints: string[];
  has_trained_model: boolean;
  vst3_plugins_count: number;
  midi_ports: {
    ports: string[];
    hardware_ports: string[];
    recommended_port: string;
    status: string;
    detail?: string | null;
  };
}
