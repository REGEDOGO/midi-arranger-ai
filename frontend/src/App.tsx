import React, { useCallback, useEffect, useRef, useState } from "react";
import { api, connectWebSocket } from "./api";
import { audioEngine } from "./audioEngine";
import { AiArrangeModal } from "./components/AiArrangeModal";
import { BrowserPanel } from "./components/BrowserPanel";
import { ChannelRack } from "./components/ChannelRack";
import { MixerView } from "./components/MixerView";
import { PianoRollView } from "./components/PianoRollView";
import { PlaylistView } from "./components/PlaylistView";
import { TopToolbar, type ViewTab } from "./components/TopToolbar";
import type {
  BrowserItems,
  DawTrack,
  MasteringFXConfig,
  MasteringMetrics,
  MidiNote,
  MixerChannel,
  PlaylistClip,
  SongSection,
  TrainStatus,
} from "./types";

const INITIAL_SECTIONS: SongSection[] = [
  { id: "sec_intro", label: "Intro", start_bar: 0, end_bar: 2, color: "#38bdf8" },
  { id: "sec_verse", label: "Verse", start_bar: 2, end_bar: 6, color: "#00e5a8" },
  { id: "sec_hook", label: "Hook", start_bar: 6, end_bar: 10, color: "#ff7a00" },
  { id: "sec_bridge", label: "Bridge", start_bar: 10, end_bar: 12, color: "#a855f7" },
  { id: "sec_outro", label: "Outro", start_bar: 12, end_bar: 16, color: "#f59e0b" },
];

const INITIAL_TRACKS: DawTrack[] = [
  {
    id: "ch_drums_1",
    name: "Drums (Channel 10)",
    role: "drums",
    program: -1,
    is_drum: true,
    color: "#ff7a00",
    mixer_channel: 1,
    midi_channel: 10,
    volume: 0.9,
    pan: 0,
    muted: false,
    solo: false,
    vst3_plugin_id: "builtin_synth_drums",
    steps: [true, false, true, false, true, false, true, false, true, false, true, true, true, false, true, false],
    notes: [
      { id: "d1", pitch: 36, start_beat: 0, duration_beat: 0.5, velocity: 112 },
      { id: "d2", pitch: 42, start_beat: 0.5, duration_beat: 0.25, velocity: 84 },
      { id: "d3", pitch: 38, start_beat: 1, duration_beat: 0.5, velocity: 104 },
      { id: "d4", pitch: 42, start_beat: 1.5, duration_beat: 0.25, velocity: 84 },
      { id: "d5", pitch: 36, start_beat: 2.5, duration_beat: 0.5, velocity: 110 },
      { id: "d6", pitch: 38, start_beat: 3, duration_beat: 0.5, velocity: 104 },
    ],
  },
  {
    id: "ch_bass_2",
    name: "808 Sub Bass (GM 38)",
    role: "bass",
    program: 38,
    is_drum: false,
    color: "#00e5a8",
    mixer_channel: 2,
    midi_channel: 1,
    volume: 0.85,
    pan: 0,
    muted: false,
    solo: false,
    vst3_plugin_id: "builtin_synth_808",
    steps: [true, false, false, false, false, false, true, false, false, false, true, false, false, false, false, false],
    notes: [
      { id: "b1", pitch: 36, start_beat: 0, duration_beat: 1.5, velocity: 108 },
      { id: "b2", pitch: 36, start_beat: 1.5, duration_beat: 1.0, velocity: 98 },
      { id: "b3", pitch: 43, start_beat: 2.5, duration_beat: 1.25, velocity: 104 },
    ],
  },
  {
    id: "ch_chords_3",
    name: "Rhodes Chords (GM 4)",
    role: "chords",
    program: 4,
    is_drum: false,
    color: "#38bdf8",
    mixer_channel: 3,
    midi_channel: 2,
    volume: 0.78,
    pan: -0.1,
    muted: false,
    solo: false,
    vst3_plugin_id: "builtin_synth_keys",
    steps: [true, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false],
    notes: [
      { id: "c1", pitch: 60, start_beat: 0, duration_beat: 3.75, velocity: 80 },
      { id: "c2", pitch: 63, start_beat: 0, duration_beat: 3.75, velocity: 80 },
      { id: "c3", pitch: 67, start_beat: 0, duration_beat: 3.75, velocity: 80 },
    ],
  },
  {
    id: "ch_lead_4",
    name: "PolyLead Melody (GM 80)",
    role: "lead",
    program: 80,
    is_drum: false,
    color: "#f59e0b",
    mixer_channel: 4,
    midi_channel: 3,
    volume: 0.8,
    pan: 0.1,
    muted: false,
    solo: false,
    vst3_plugin_id: "builtin_synth_lead",
    steps: [true, false, true, false, false, false, true, false, true, false, false, false, true, false, false, false],
    notes: [
      { id: "l1", pitch: 72, start_beat: 0, duration_beat: 0.75, velocity: 96 },
      { id: "l2", pitch: 75, start_beat: 1, duration_beat: 0.75, velocity: 92 },
      { id: "l3", pitch: 79, start_beat: 2, duration_beat: 0.75, velocity: 98 },
      { id: "l4", pitch: 74, start_beat: 3, duration_beat: 0.75, velocity: 90 },
    ],
  },
];

function buildClipsFromTracks(tracks: DawTrack[], totalBars: number): PlaylistClip[] {
  return tracks.map((tr, idx) => {
    const maxBeat = tr.notes.reduce((acc, n) => Math.max(acc, n.start_beat + n.duration_beat), 4);
    const bars = Math.max(1, Math.min(totalBars, Math.ceil(maxBeat / 4)));
    return {
      id: `clip_${tr.id}`,
      name: tr.name,
      track_index: idx % 8,
      start_bar: 0,
      duration_bars: bars,
      color: tr.color,
      kind: "pattern",
      channel_id: tr.id,
    };
  });
}

export default function App() {
  const [tracks, setTracks] = useState<DawTrack[]>(INITIAL_TRACKS);
  const [clips, setClips] = useState<PlaylistClip[]>(() => buildClipsFromTracks(INITIAL_TRACKS, 8));
  const [sections] = useState<SongSection[]>(INITIAL_SECTIONS);
  const [selectedSectionId, setSelectedSectionId] = useState<string | null>("sec_verse");
  const [selectedChannelId, setSelectedChannelId] = useState<string>(INITIAL_TRACKS[3].id);

  const [bpm, setBpm] = useState<number>(135);
  const [totalBars, setTotalBars] = useState<number>(8);
  const [patMode, setPatMode] = useState<boolean>(false);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [isRecording, setIsRecording] = useState<boolean>(false);
  const [currentBeat, setCurrentBeat] = useState<number>(0);
  const [activeView, setActiveView] = useState<ViewTab>("split");

  const [selectedKey, setSelectedKey] = useState("C");
  const [selectedScale, setSelectedScale] = useState("Minor");
  const [selectedMood, setSelectedMood] = useState("Dark Trap");
  const [scalePitchClasses, setScalePitchClasses] = useState<number[]>([0, 2, 3, 5, 7, 8, 10]);

  const [browserItems, setBrowserItems] = useState<BrowserItems>({
    midi_files: [],
    chord_presets: [],
    plugins: [],
    checkpoints: [],
  });
  const [mixerChannels, setMixerChannels] = useState<MixerChannel[]>([]);
  const [channelLevels, setChannelLevels] = useState<number[]>(new Array(17).fill(0.15));
  const [metrics, setMetrics] = useState<MasteringMetrics>({
    lufs: -14.2,
    peak_db: -1.1,
    rms_db: -16.8,
    spectrum: new Array(32).fill(0.25),
    eq_curve: [],
  });

  const [cpuPercent, setCpuPercent] = useState(8);
  const [ramPercent, setRamPercent] = useState(32);
  const [wsConnected, setWsConnected] = useState(false);
  const [midiPorts, setMidiPorts] = useState<string[]>(["FL Studio Virtual LoopMIDI (Simulated)"]);
  const [recommendedPort, setRecommendedPort] = useState("FL Studio Virtual LoopMIDI (Simulated)");

  const [aiModalOpen, setAiModalOpen] = useState(false);
  const [aiModalTab, setAiModalTab] = useState<"arrange" | "train" | "bridge">("arrange");
  const [isBusy, setIsBusy] = useState(false);
  const [statusMessage, setStatusMessage] = useState("Gotowy. Załaduj lub wygeneruj układ wielościeżkowy.");
  const [lastExportLinks, setLastExportLinks] = useState<{
    midiUrl?: string | null;
    wavUrl?: string | null;
    zipUrl?: string | null;
  }>({});
  const [trainStatus, setTrainStatus] = useState<TrainStatus>({
    running: false,
    stage: "idle",
    current_epoch: 0,
    total_epochs: 0,
    history: [],
    logs: [],
    last_error: null,
  });

  const tracksRef = useRef(tracks);
  tracksRef.current = tracks;
  const bpmRef = useRef(bpm);
  bpmRef.current = bpm;
  const patModeRef = useRef(patMode);
  patModeRef.current = patMode;
  const totalBarsRef = useRef(totalBars);
  totalBarsRef.current = totalBars;
  const beatRef = useRef(currentBeat);
  beatRef.current = currentBeat;

  const refreshAllMetadata = useCallback(async () => {
    try {
      const [health, browser, mixer, ports, train] = await Promise.all([
        api.getHealth(),
        api.getBrowserItems(),
        api.getMixerState(),
        api.getFlPorts(),
        api.getTrainingStatus(),
      ]);
      setCpuPercent(health.cpu_percent);
      setRamPercent(health.ram_percent);
      setBrowserItems(browser);
      setMixerChannels(mixer.channels);
      setMidiPorts(ports.ports);
      setRecommendedPort(ports.recommended_port);
      setTrainStatus(train);
    } catch (err) {
      setStatusMessage(`Błąd połączenia z backendem FastAPI: ${String(err)}`);
    }
  }, []);

  useEffect(() => {
    void refreshAllMetadata();
    const ws = connectWebSocket((eventType, payload) => {
      if (eventType === "connected") {
        setWsConnected(true);
      } else if (eventType === "telemetry") {
        setCpuPercent(Number(payload.cpu_percent ?? 0));
        setRamPercent(Number(payload.ram_percent ?? 0));
      } else if (eventType === "train_progress") {
        setTrainStatus(payload as unknown as TrainStatus);
      }
    });
    ws.onopen = () => setWsConnected(true);
    ws.onclose = () => setWsConnected(false);
    return () => ws.close();
  }, [refreshAllMetadata]);

  // Real-time Web Audio playback clock
  useEffect(() => {
    if (!isPlaying) return;
    const tickMs = 50;
    const timer = window.setInterval(() => {
      const prevBeat = beatRef.current;
      const beatsPerTick = (bpmRef.current / 60) * (tickMs / 1000);
      const maxBeats = patModeRef.current ? 4 : Math.max(4, totalBarsRef.current * 4);
      let nextBeat = prevBeat + beatsPerTick;

      if (nextBeat >= maxBeats) {
        audioEngine.playBeatWindow(
          tracksRef.current,
          prevBeat,
          maxBeats,
          bpmRef.current,
          patModeRef.current
        );
        nextBeat = nextBeat - maxBeats;
      } else {
        const levels = audioEngine.playBeatWindow(
          tracksRef.current,
          prevBeat,
          nextBeat,
          bpmRef.current,
          patModeRef.current
        );
        setChannelLevels((prev) =>
          prev.map((v, i) => Math.max(levels[i] ?? 0, v * 0.82))
        );
      }
      setCurrentBeat(nextBeat);
    }, tickMs);
    return () => window.clearInterval(timer);
  }, [isPlaying]);

  const currentStep = Math.floor((currentBeat * 4) % 16);

  const handleToggleStep = (id: string, stepIdx: number) => {
    setTracks((prev) =>
      prev.map((tr) => {
        if (tr.id !== id) return tr;
        const nextSteps = [...tr.steps];
        const nextVal = !nextSteps[stepIdx];
        nextSteps[stepIdx] = nextVal;
        const beatPos = stepIdx * 0.25;
        const defaultPitch = tr.is_drum ? 36 : tr.role === "bass" ? 36 : tr.role === "chords" ? 60 : 72;
        let nextNotes = [...tr.notes];
        if (nextVal) {
          audioEngine.auditionNote(defaultPitch, tr.is_drum, tr.role);
          if (!nextNotes.some((n) => Math.abs(n.start_beat - beatPos) < 0.05)) {
            nextNotes.push({
              id: `stp_${id}_${stepIdx}_${Date.now()}`,
              pitch: defaultPitch,
              start_beat: beatPos,
              duration_beat: 0.25,
              velocity: 100,
            });
          }
        } else {
          nextNotes = nextNotes.filter((n) => Math.abs(n.start_beat - beatPos) >= 0.05);
        }
        return { ...tr, steps: nextSteps, notes: nextNotes };
      })
    );
  };

  const handleAddChannel = () => {
    const idx = tracks.length + 1;
    const newCh: DawTrack = {
      id: `ch_custom_${Date.now()}`,
      name: `Custom Synth ${idx}`,
      role: "lead",
      program: 81,
      is_drum: false,
      color: "#ec4899",
      mixer_channel: Math.min(16, idx),
      midi_channel: Math.min(16, idx),
      volume: 0.85,
      pan: 0,
      muted: false,
      solo: false,
      vst3_plugin_id: "builtin_synth_lead",
      steps: new Array(16).fill(false),
      notes: [],
    };
    setTracks((prev) => [...prev, newCh]);
    setSelectedChannelId(newCh.id);
    setClips((prev) => [
      ...prev,
      {
        id: `clip_${newCh.id}`,
        name: newCh.name,
        track_index: Math.min(7, tracks.length),
        start_bar: 0,
        duration_bars: 4,
        color: newCh.color,
        kind: "pattern",
        channel_id: newCh.id,
      },
    ]);
  };

  const handleLoadMidi = async (path: string) => {
    setIsBusy(true);
    try {
      const data = await api.loadMidiFile(path);
      setTracks(data.tracks);
      setBpm(data.bpm);
      setTotalBars(data.bars);
      setClips(buildClipsFromTracks(data.tracks, data.bars));
      if (data.tracks[0]) setSelectedChannelId(data.tracks[0].id);
      setStatusMessage(`Wczytano MIDI: ${path} (${data.tracks.length} ścieżek @ ${data.bpm} BPM)`);
    } catch (err) {
      setStatusMessage(`Błąd wczytywania MIDI: ${String(err)}`);
    } finally {
      setIsBusy(false);
    }
  };

  const handleGenerateArrangement = async (params: {
    mode: "from_scratch" | "continuation";
    bars: number;
    temperature: number;
    top_p: number;
    top_k: number;
    key: string;
    scale: string;
    mood: string;
    checkpoint: string;
  }) => {
    setIsBusy(true);
    setStatusMessage("Generowanie wielościeżkowego układu AI (LlamaForCausalLM + REMI+)...");
    try {
      const res = await api.generateArrangement({
        ...params,
        bpm,
        seed_tracks: params.mode === "continuation" ? tracks : undefined,
        render_audio: true,
      });
      setTracks(res.tracks);
      setTotalBars(res.bars);
      setSelectedKey(params.key);
      setSelectedScale(params.scale);
      setSelectedMood(params.mood);
      setClips(buildClipsFromTracks(res.tracks, res.bars));
      if (res.metrics) setMetrics(res.metrics);
      if (res.tracks[0]) setSelectedChannelId(res.tracks[0].id);
      setLastExportLinks({ midiUrl: res.midi_url, wavUrl: res.audio_url });
      setAiModalOpen(false);
      await refreshAllMetadata();
      setStatusMessage(`Wygenerowano ${res.bars} taktów (${res.tracks.length} ścieżek). Gotowe do odsłuchu i eksportu!`);
    } catch (err) {
      setStatusMessage(`Błąd generacji AI: ${String(err)}`);
    } finally {
      setIsBusy(false);
    }
  };

  const handleGenerateChords = async (bars: number, overrideKey?: string, overrideScale?: string, overrideMood?: string) => {
    const k = overrideKey ?? selectedKey;
    const s = overrideScale ?? selectedScale;
    const m = overrideMood ?? selectedMood;
    setIsBusy(true);
    try {
      const res = await api.generateChords({ key: k, scale: s, mood: m, bars, bpm });
      setScalePitchClasses(res.scale_pitch_classes);
      setTracks((prev) =>
        prev.map((tr) => {
          if (tr.role === "chords") return { ...tr, notes: res.chord_notes };
          if (tr.role === "bass") return { ...tr, notes: res.bass_notes };
          return tr;
        })
      );
      setStatusMessage(
        `Smart Chord Assistant: ${k} ${s} (${m}) — progresja ${res.chords.map((c) => c.name).join(" → ")}`
      );
    } catch (err) {
      setStatusMessage(`Błąd Smart Chords: ${String(err)}`);
    } finally {
      setIsBusy(false);
    }
  };

  const handleAiInpaint = async (channelId: string, startBar: number, endBar: number) => {
    setIsBusy(true);
    setStatusMessage(`AI Inpainting w taktach ${startBar + 1}–${endBar}...`);
    try {
      const res = await api.inpaintPianoRoll({
        tracks,
        channel_id: channelId,
        start_bar: startBar,
        end_bar: endBar,
        bpm,
        key: selectedKey,
        scale: selectedScale,
        mood: selectedMood,
        temperature: 0.9,
        top_p: 0.92,
      });
      setTracks(res.tracks);
      setStatusMessage(`Uzupełniono wariację AI dla taktów ${startBar + 1}–${endBar}.`);
    } catch (err) {
      setStatusMessage(`Błąd AI Inpainting: ${String(err)}`);
    } finally {
      setIsBusy(false);
    }
  };

  const handleSeparateStems = async (file: File | null, useDemo: boolean) => {
    setIsBusy(true);
    setStatusMessage("Separacja stemów audio (Vocals, Drums, Bass, Other)...");
    try {
      const res = await api.separateStems(file, bpm, useDemo);
      const stemClips: PlaylistClip[] = res.stems.map((s) => ({
        id: s.id,
        name: s.name,
        track_index: s.track_index,
        start_bar: s.start_bar,
        duration_bars: Math.max(2, s.duration_bars),
        color: s.color,
        kind: "stem",
        audio_url: s.audio_url,
        waveform: s.waveform,
      }));
      setClips((prev) => [...prev.filter((c) => c.kind !== "stem"), ...stemClips]);
      setStatusMessage(`Rozdzielono na 4 stemy (${res.engine}) i dodano na Playlistę!`);
    } catch (err) {
      setStatusMessage(`Błąd separacji stemów: ${String(err)}`);
    } finally {
      setIsBusy(false);
    }
  };

  const handleAudioToMidi = async (file: File | null, useAsSeed: boolean, useDemo: boolean) => {
    setIsBusy(true);
    setStatusMessage("Transkrypcja Audio-to-MIDI...");
    try {
      const res = await api.audioToMidi(file, bpm, totalBars, useAsSeed, useDemo);
      if (res.ai_arrangement) {
        setTracks(res.ai_arrangement.tracks);
        setClips(buildClipsFromTracks(res.ai_arrangement.tracks, res.ai_arrangement.bars));
        setLastExportLinks({ midiUrl: res.ai_arrangement.midi_url });
        setStatusMessage(
          `Audio-to-MIDI (${res.num_notes} nut) → LlamaForCausalLM wygenerował pełną aranżację!`
        );
      } else {
        setTracks((prev) =>
          prev.map((tr, idx) =>
            tr.role === "lead" || idx === prev.length - 1 ? { ...tr, notes: res.notes } : tr
          )
        );
        setStatusMessage(`Audio-to-MIDI (${res.engine}): wczytano ${res.num_notes} nut do Piano Rolla.`);
      }
      await refreshAllMetadata();
    } catch (err) {
      setStatusMessage(`Błąd Audio-to-MIDI: ${String(err)}`);
    } finally {
      setIsBusy(false);
    }
  };

  const handleUpdateMixerFx = async (
    channelIndex: number,
    params: Partial<MasteringFXConfig> & { volume?: number; pan?: number; muted?: boolean; solo?: boolean }
  ) => {
    setMixerChannels((prev) =>
      prev.map((ch) => {
        if (ch.index !== channelIndex) return ch;
        const nextFx = { ...ch.fx };
        for (const [k, v] of Object.entries(params)) {
          if (k in nextFx && v !== undefined) {
            (nextFx as Record<string, unknown>)[k] = v;
          }
        }
        return {
          ...ch,
          volume: params.volume ?? ch.volume,
          pan: params.pan ?? ch.pan,
          muted: params.muted ?? ch.muted,
          solo: params.solo ?? ch.solo,
          fx: nextFx,
        };
      })
    );
    try {
      const res = await api.updateMastering({
        channel_index: channelIndex,
        fx_params: params,
        tracks,
        bpm,
        bars: totalBars,
        render_audio: false,
      });
      setMetrics(res.metrics);
    } catch {
      // keep optimistic UI update
    }
  };

  const handleRenderMasterPreview = async () => {
    setIsBusy(true);
    setStatusMessage("Renderowanie audio przez VST3 / Pedalboard Mastering Rack...");
    try {
      const res = await api.updateMastering({
        channel_index: 0,
        fx_params: {},
        tracks,
        bpm,
        bars: totalBars,
        render_audio: true,
      });
      setMetrics(res.metrics);
      if (res.audio_url) {
        setLastExportLinks((prev) => ({ ...prev, wavUrl: res.audio_url }));
        audioEngine.playWavUrl(res.audio_url);
      }
      setStatusMessage(
        `Wyrenderowano Master WAV | LUFS: ${res.metrics.lufs.toFixed(1)} | Peak: ${res.metrics.peak_db.toFixed(1)} dB`
      );
    } catch (err) {
      setStatusMessage(`Błąd renderowania audio: ${String(err)}`);
    } finally {
      setIsBusy(false);
    }
  };

  const handleExportFlPackage = async (targetDir = "", renderStems = true) => {
    setIsBusy(true);
    setStatusMessage("Eksportowanie wielościeżkowego .mid i stemów .wav dla FL Studio...");
    try {
      const res = await api.exportFlPackage({
        tracks,
        bpm,
        bars: totalBars,
        target_dir: targetDir || undefined,
        render_stems: renderStems,
      });
      setLastExportLinks({
        midiUrl: res.multitrack_midi_url,
        wavUrl: res.master_wav_url,
        zipUrl: res.zip_url,
      });
      setStatusMessage(
        `Wyeksportowano ${res.files_count} plików do ${res.export_dir} (paczka .zip gotowa!)`
      );
    } catch (err) {
      setStatusMessage(`Błąd eksportu FL Studio: ${String(err)}`);
    } finally {
      setIsBusy(false);
    }
  };

  return (
    <div className="h-screen w-screen bg-fl-chassis text-fl-text flex flex-col overflow-hidden">
      <TopToolbar
        isPlaying={isPlaying}
        isRecording={isRecording}
        patMode={patMode}
        bpm={bpm}
        currentBeat={currentBeat}
        activeView={activeView}
        cpuPercent={cpuPercent}
        ramPercent={ramPercent}
        lufs={metrics.lufs}
        peakDb={metrics.peak_db}
        selectedKey={selectedKey}
        selectedScale={selectedScale}
        wsConnected={wsConnected}
        isBusy={isBusy}
        onPlayPause={() => {
          if (isPlaying) {
            setIsPlaying(false);
            audioEngine.stopWav();
          } else {
            setIsPlaying(true);
          }
        }}
        onStop={() => {
          setIsPlaying(false);
          setCurrentBeat(0);
          audioEngine.stopWav();
        }}
        onToggleRecord={() => setIsRecording((r) => !r)}
        onTogglePatMode={() => {
          setPatMode((p) => !p);
          setCurrentBeat(0);
        }}
        onBpmChange={setBpm}
        onViewChange={setActiveView}
        onOpenAiModal={(tab) => {
          setAiModalTab(tab);
          setAiModalOpen(true);
        }}
        onQuickExportFl={() => void handleExportFlPackage("", true)}
        onPreviewMasterWav={() => void handleRenderMasterPreview()}
      />

      {/* Main Studio Area */}
      <div className="flex-1 flex overflow-hidden min-h-0">
        <BrowserPanel
          items={browserItems}
          bpm={bpm}
          isBusy={isBusy}
          onRefresh={() => void refreshAllMetadata()}
          onRescanVst3={async () => {
            setIsBusy(true);
            try {
              const res = await api.scanVst3Plugins();
              await refreshAllMetadata();
              setStatusMessage(`Przeskanowano wtyczki VST3: wykryto ${res.total} (${res.external_vst3_count} zewnętrznych).`);
            } finally {
              setIsBusy(false);
            }
          }}
          onLoadMidi={(path) => void handleLoadMidi(path)}
          onApplyChordPreset={(mood, scale) => {
            setSelectedMood(mood);
            setSelectedScale(scale);
            void handleGenerateChords(4, selectedKey, scale, mood);
          }}
          onSeparateStems={(file, useDemo) => void handleSeparateStems(file, useDemo)}
          onAudioToMidi={(file, useAsSeed, useDemo) =>
            void handleAudioToMidi(file, useAsSeed, useDemo)
          }
          onOpenTrainer={() => {
            setAiModalTab("train");
            setAiModalOpen(true);
          }}
        />

        {/* Workspace Windows */}
        <main className="flex-1 p-1.5 overflow-hidden flex flex-col gap-1.5 min-w-0">
          {activeView === "split" && (
            <>
              <div className="grid grid-cols-1 xl:grid-cols-2 gap-1.5 h-[44%] min-h-[220px]">
                <ChannelRack
                  tracks={tracks}
                  selectedChannelId={selectedChannelId}
                  currentStep={currentStep}
                  isPlaying={isPlaying}
                  plugins={browserItems.plugins}
                  onSelectChannel={setSelectedChannelId}
                  onOpenPianoRoll={(id) => {
                    setSelectedChannelId(id);
                    setActiveView("pianoroll");
                  }}
                  onToggleMute={(id) =>
                    setTracks((prev) =>
                      prev.map((t) => (t.id === id ? { ...t, muted: !t.muted } : t))
                    )
                  }
                  onToggleSolo={(id) =>
                    setTracks((prev) =>
                      prev.map((t) => (t.id === id ? { ...t, solo: !t.solo } : t))
                    )
                  }
                  onUpdateTrack={(id, patch) =>
                    setTracks((prev) =>
                      prev.map((t) => (t.id === id ? { ...t, ...patch } : t))
                    )
                  }
                  onToggleStep={handleToggleStep}
                  onAssignVst3={(channelId, pluginId) => {
                    setTracks((prev) =>
                      prev.map((t) =>
                        t.id === channelId ? { ...t, vst3_plugin_id: pluginId } : t
                      )
                    );
                    void api.assignPlugin({
                      target_type: "channel",
                      channel_id: channelId,
                      plugin_id: pluginId,
                    });
                  }}
                  onAddChannel={handleAddChannel}
                  onDropMidi={(path) => void handleLoadMidi(path)}
                />
                <PlaylistView
                  clips={clips}
                  sections={sections}
                  selectedSectionId={selectedSectionId}
                  totalBars={totalBars}
                  currentBeat={currentBeat}
                  isPlaying={isPlaying}
                  onSelectSection={(sec) => setSelectedSectionId(sec.id)}
                  onUpdateClip={(id, patch) =>
                    setClips((prev) =>
                      prev.map((c) => (c.id === id ? { ...c, ...patch } : c))
                    )
                  }
                  onDuplicateClip={(clip) =>
                    setClips((prev) => [
                      ...prev,
                      {
                        ...clip,
                        id: `${clip.id}_dup_${Date.now()}`,
                        start_bar: clip.start_bar + clip.duration_bars,
                      },
                    ])
                  }
                  onDeleteClip={(id) =>
                    setClips((prev) => prev.filter((c) => c.id !== id))
                  }
                  onSeekBeat={(b) => setCurrentBeat(b)}
                  onDropMidi={(path) => void handleLoadMidi(path)}
                  onApplyChordPreset={(mood, scale) => {
                    setSelectedMood(mood);
                    setSelectedScale(scale);
                    void handleGenerateChords(4, selectedKey, scale, mood);
                  }}
                  onAiExtendSection={(sec) =>
                    void handleAiInpaint(selectedChannelId, sec.start_bar, sec.end_bar)
                  }
                />
              </div>
              <div className="grid grid-cols-1 xl:grid-cols-2 gap-1.5 flex-1 min-h-[240px] overflow-hidden">
                <PianoRollView
                  tracks={tracks}
                  selectedChannelId={selectedChannelId}
                  totalBars={totalBars}
                  currentBeat={currentBeat}
                  selectedKey={selectedKey}
                  selectedScale={selectedScale}
                  selectedMood={selectedMood}
                  scalePitchClasses={scalePitchClasses}
                  isBusy={isBusy}
                  onSelectChannel={setSelectedChannelId}
                  onUpdateNotes={(chId, notes) =>
                    setTracks((prev) =>
                      prev.map((t) => (t.id === chId ? { ...t, notes } : t))
                    )
                  }
                  onKeyScaleMoodChange={(k, s, m) => {
                    setSelectedKey(k);
                    setSelectedScale(s);
                    setSelectedMood(m);
                  }}
                  onGenerateChords={(b) => void handleGenerateChords(b)}
                  onAiInpaint={(chId, sBar, eBar) => void handleAiInpaint(chId, sBar, eBar)}
                />
                <MixerView
                  channels={mixerChannels}
                  channelLevels={channelLevels}
                  metrics={metrics}
                  plugins={browserItems.plugins}
                  isBusy={isBusy}
                  onUpdateFx={(chIdx, params) => void handleUpdateMixerFx(chIdx, params)}
                  onAssignSlot={(chIdx, slotIdx, pluginId, enabled) => {
                    setMixerChannels((prev) =>
                      prev.map((ch) =>
                        ch.index === chIdx
                          ? {
                              ...ch,
                              slots: ch.slots.map((sl) =>
                                sl.slot === slotIdx ? { ...sl, plugin_id: pluginId, enabled } : sl
                              ),
                            }
                          : ch
                      )
                    );
                    void api.updateMixerSlot({
                      channel_index: chIdx,
                      slot_index: slotIdx,
                      plugin_id: pluginId,
                      enabled,
                    });
                  }}
                  onRenderMaster={() => void handleRenderMasterPreview()}
                />
              </div>
            </>
          )}

          {activeView === "rack" && (
            <div className="flex-1 overflow-hidden">
              <ChannelRack
                tracks={tracks}
                selectedChannelId={selectedChannelId}
                currentStep={currentStep}
                isPlaying={isPlaying}
                plugins={browserItems.plugins}
                onSelectChannel={setSelectedChannelId}
                onOpenPianoRoll={(id) => {
                  setSelectedChannelId(id);
                  setActiveView("pianoroll");
                }}
                onToggleMute={(id) =>
                  setTracks((prev) =>
                    prev.map((t) => (t.id === id ? { ...t, muted: !t.muted } : t))
                  )
                }
                onToggleSolo={(id) =>
                  setTracks((prev) =>
                    prev.map((t) => (t.id === id ? { ...t, solo: !t.solo } : t))
                  )
                }
                onUpdateTrack={(id, patch) =>
                  setTracks((prev) =>
                    prev.map((t) => (t.id === id ? { ...t, ...patch } : t))
                  )
                }
                onToggleStep={handleToggleStep}
                onAssignVst3={(channelId, pluginId) => {
                  setTracks((prev) =>
                    prev.map((t) =>
                      t.id === channelId ? { ...t, vst3_plugin_id: pluginId } : t
                    )
                  );
                  void api.assignPlugin({
                    target_type: "channel",
                    channel_id: channelId,
                    plugin_id: pluginId,
                  });
                }}
                onAddChannel={handleAddChannel}
                onDropMidi={(path) => void handleLoadMidi(path)}
              />
            </div>
          )}

          {activeView === "playlist" && (
            <PlaylistView
              clips={clips}
              sections={sections}
              selectedSectionId={selectedSectionId}
              totalBars={totalBars}
              currentBeat={currentBeat}
              isPlaying={isPlaying}
              onSelectSection={(sec) => setSelectedSectionId(sec.id)}
              onUpdateClip={(id, patch) =>
                setClips((prev) =>
                  prev.map((c) => (c.id === id ? { ...c, ...patch } : c))
                )
              }
              onDuplicateClip={(clip) =>
                setClips((prev) => [
                  ...prev,
                  {
                    ...clip,
                    id: `${clip.id}_dup_${Date.now()}`,
                    start_bar: clip.start_bar + clip.duration_bars,
                  },
                ])
              }
              onDeleteClip={(id) => setClips((prev) => prev.filter((c) => c.id !== id))}
              onSeekBeat={(b) => setCurrentBeat(b)}
              onDropMidi={(path) => void handleLoadMidi(path)}
              onApplyChordPreset={(mood, scale) => {
                setSelectedMood(mood);
                setSelectedScale(scale);
                void handleGenerateChords(4, selectedKey, scale, mood);
              }}
              onAiExtendSection={(sec) =>
                void handleAiInpaint(selectedChannelId, sec.start_bar, sec.end_bar)
              }
            />
          )}

          {activeView === "pianoroll" && (
            <PianoRollView
              tracks={tracks}
              selectedChannelId={selectedChannelId}
              totalBars={totalBars}
              currentBeat={currentBeat}
              selectedKey={selectedKey}
              selectedScale={selectedScale}
              selectedMood={selectedMood}
              scalePitchClasses={scalePitchClasses}
              isBusy={isBusy}
              onSelectChannel={setSelectedChannelId}
              onUpdateNotes={(chId, notes) =>
                setTracks((prev) =>
                  prev.map((t) => (t.id === chId ? { ...t, notes } : t))
                )
              }
              onKeyScaleMoodChange={(k, s, m) => {
                setSelectedKey(k);
                setSelectedScale(s);
                setSelectedMood(m);
              }}
              onGenerateChords={(b) => void handleGenerateChords(b)}
              onAiInpaint={(chId, sBar, eBar) => void handleAiInpaint(chId, sBar, eBar)}
            />
          )}

          {activeView === "mixer" && (
            <MixerView
              channels={mixerChannels}
              channelLevels={channelLevels}
              metrics={metrics}
              plugins={browserItems.plugins}
              isBusy={isBusy}
              onUpdateFx={(chIdx, params) => void handleUpdateMixerFx(chIdx, params)}
              onAssignSlot={(chIdx, slotIdx, pluginId, enabled) => {
                setMixerChannels((prev) =>
                  prev.map((ch) =>
                    ch.index === chIdx
                      ? {
                          ...ch,
                          slots: ch.slots.map((sl) =>
                            sl.slot === slotIdx ? { ...sl, plugin_id: pluginId, enabled } : sl
                          ),
                        }
                      : ch
                  )
                );
                void api.updateMixerSlot({
                  channel_index: chIdx,
                  slot_index: slotIdx,
                  plugin_id: pluginId,
                  enabled,
                });
              }}
              onRenderMaster={() => void handleRenderMasterPreview()}
            />
          )}
        </main>
      </div>

      {/* Bottom Status Bar */}
      <footer className="h-6 bg-fl-panel border-t border-fl-border px-3 flex items-center justify-between text-[10px] shrink-0">
        <span className="text-fl-muted truncate">{statusMessage}</span>
        <div className="flex items-center gap-3 shrink-0 font-mono">
          {lastExportLinks.midiUrl && (
            <a href={lastExportLinks.midiUrl} download className="text-fl-orange hover:underline">
              [Pobierz .MID]
            </a>
          )}
          {lastExportLinks.wavUrl && (
            <a href={lastExportLinks.wavUrl} download className="text-fl-mint hover:underline">
              [Pobierz .WAV]
            </a>
          )}
          {lastExportLinks.zipUrl && (
            <a href={lastExportLinks.zipUrl} download className="text-fl-amber hover:underline">
              [Pobierz .ZIP]
            </a>
          )}
        </div>
      </footer>

      <AiArrangeModal
        isOpen={aiModalOpen}
        activeTab={aiModalTab}
        bpm={bpm}
        selectedKey={selectedKey}
        selectedScale={selectedScale}
        selectedMood={selectedMood}
        checkpoints={browserItems.checkpoints}
        midiPorts={midiPorts}
        recommendedPort={recommendedPort}
        trainStatus={trainStatus}
        isBusy={isBusy}
        lastExportLinks={lastExportLinks}
        onClose={() => setAiModalOpen(false)}
        onChangeTab={setAiModalTab}
        onGenerate={(p) => void handleGenerateArrangement(p)}
        onStartTraining={async (p) => {
          try {
            const res = await api.startTraining(p);
            setTrainStatus(res.training);
            setStatusMessage("Rozpoczęto trening modelu LlamaForCausalLM w tle.");
          } catch (err) {
            setStatusMessage(`Błąd startu treningu: ${String(err)}`);
          }
        }}
        onStopTraining={async () => {
          const res = await api.stopTraining();
          setTrainStatus(res.training);
        }}
        onSendToFlPort={async (port) => {
          setIsBusy(true);
          try {
            const res = await api.sendToFlBridge({ tracks, bpm, port_name: port });
            setStatusMessage(
              `FL Studio Bridge: wysłano ${res.dispatched_events} zdarzeń MIDI na port '${res.port}'${res.simulated ? " (tryb symulacji)" : ""}.`
            );
          } catch (err) {
            setStatusMessage(`Błąd FL Bridge: ${String(err)}`);
          } finally {
            setIsBusy(false);
          }
        }}
        onExportFlPackage={(dir, stems) => void handleExportFlPackage(dir, stems)}
      />
    </div>
  );
}
