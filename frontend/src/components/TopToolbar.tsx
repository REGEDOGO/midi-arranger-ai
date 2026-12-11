import React, { useRef } from "react";
import {
  Activity,
  Cpu,
  Download,
  LayoutGrid,
  ListMusic,
  Pause,
  Piano,
  Play,
  Radio,
  Sliders,
  Sparkles,
  Square,
  Volume2,
} from "lucide-react";

export type ViewTab = "split" | "rack" | "playlist" | "pianoroll" | "mixer";

interface TopToolbarProps {
  isPlaying: boolean;
  isRecording: boolean;
  patMode: boolean;
  bpm: number;
  currentBeat: number;
  activeView: ViewTab;
  cpuPercent: number;
  ramPercent: number;
  lufs: number;
  peakDb: number;
  selectedKey: string;
  selectedScale: string;
  wsConnected: boolean;
  isBusy: boolean;
  onPlayPause: () => void;
  onStop: () => void;
  onToggleRecord: () => void;
  onTogglePatMode: () => void;
  onBpmChange: (bpm: number) => void;
  onViewChange: (view: ViewTab) => void;
  onOpenAiModal: (tab: "arrange" | "train" | "bridge") => void;
  onQuickExportFl: () => void;
  onPreviewMasterWav: () => void;
}

export const TopToolbar: React.FC<TopToolbarProps> = ({
  isPlaying,
  isRecording,
  patMode,
  bpm,
  currentBeat,
  activeView,
  cpuPercent,
  ramPercent,
  lufs,
  peakDb,
  selectedKey,
  selectedScale,
  wsConnected,
  isBusy,
  onPlayPause,
  onStop,
  onToggleRecord,
  onTogglePatMode,
  onBpmChange,
  onViewChange,
  onOpenAiModal,
  onQuickExportFl,
  onPreviewMasterWav,
}) => {
  const dragStartY = useRef<number | null>(null);
  const dragStartBpm = useRef<number>(bpm);

  const handleBpmMouseDown = (e: React.MouseEvent) => {
    dragStartY.current = e.clientY;
    dragStartBpm.current = bpm;

    const handleMove = (mv: MouseEvent) => {
      if (dragStartY.current === null) return;
      const delta = Math.round((dragStartY.current - mv.clientY) * 0.5);
      const next = Math.max(40, Math.min(250, dragStartBpm.current + delta));
      onBpmChange(next);
    };
    const handleUp = () => {
      dragStartY.current = null;
      window.removeEventListener("mousemove", handleMove);
      window.removeEventListener("mouseup", handleUp);
    };
    window.addEventListener("mousemove", handleMove);
    window.addEventListener("mouseup", handleUp);
  };

  const barNum = Math.floor(currentBeat / 4) + 1;
  const beatNum = Math.floor(currentBeat % 4) + 1;
  const stepNum = Math.floor((currentBeat * 4) % 4) + 1;
  const elapsedSec = (currentBeat * 60) / Math.max(40, bpm);
  const mins = Math.floor(elapsedSec / 60);
  const secs = Math.floor(elapsedSec % 60);

  const views: { id: ViewTab; label: string; icon: React.ReactNode }[] = [
    { id: "split", label: "Studio", icon: <LayoutGrid className="w-3.5 h-3.5" /> },
    { id: "rack", label: "Rack", icon: <Activity className="w-3.5 h-3.5" /> },
    { id: "playlist", label: "Playlist", icon: <ListMusic className="w-3.5 h-3.5" /> },
    { id: "pianoroll", label: "Piano Roll", icon: <Piano className="w-3.5 h-3.5" /> },
    { id: "mixer", label: "Mixer", icon: <Sliders className="w-3.5 h-3.5" /> },
  ];

  return (
    <header className="h-12 bg-fl-panel border-b border-fl-border px-2.5 flex items-center justify-between gap-2 shrink-0">
      {/* Brand + Transport */}
      <div className="flex items-center gap-2">
        <div className="flex items-center gap-1.5 pr-2 border-r border-fl-border">
          <div className="w-6 h-6 bg-fl-orange rounded-[2px] flex items-center justify-center text-fl-chassis font-black text-xs shadow-inner">
            FL
          </div>
          <div className="leading-tight hidden sm:block">
            <div className="text-[11px] font-bold tracking-wider uppercase text-fl-text">
              MIDI Arranger AI
            </div>
            <div className="text-[9px] text-fl-muted flex items-center gap-1">
              <span
                className={`inline-block w-1.5 h-1.5 rounded-full ${
                  wsConnected ? "bg-fl-mint" : "bg-fl-amber"
                }`}
              />
              REMI+ BPE • Llama 42M
            </div>
          </div>
        </div>

        {/* PAT / SONG Mode */}
        <div className="flex flex-col gap-0.5 bg-fl-chassis p-0.5 border border-fl-border rounded-[2px]">
          <button
            onClick={() => !patMode && onTogglePatMode()}
            className={`px-1.5 py-0.5 text-[9px] font-bold tracking-wider rounded-[1px] transition ${
              patMode
                ? "bg-fl-orange text-fl-chassis"
                : "text-fl-muted hover:text-fl-text"
            }`}
            title="Pattern Mode (Loop Channel Rack)"
          >
            PAT
          </button>
          <button
            onClick={() => patMode && onTogglePatMode()}
            className={`px-1.5 py-0.5 text-[9px] font-bold tracking-wider rounded-[1px] transition ${
              !patMode
                ? "bg-fl-mint text-fl-chassis"
                : "text-fl-muted hover:text-fl-text"
            }`}
            title="Song Mode (Full Playlist Arrangement)"
          >
            SONG
          </button>
        </div>

        {/* Transport Buttons */}
        <div className="flex items-center bg-fl-chassis border border-fl-border rounded-[2px] p-0.5 gap-0.5">
          <button
            onClick={onPlayPause}
            className={`w-7 h-7 flex items-center justify-center rounded-[1px] transition ${
              isPlaying
                ? "bg-fl-mint text-fl-chassis"
                : "bg-fl-surface text-fl-text hover:bg-fl-raised"
            }`}
            title={isPlaying ? "Pause" : "Play"}
          >
            {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          </button>
          <button
            onClick={onStop}
            className="w-7 h-7 flex items-center justify-center bg-fl-surface text-fl-text hover:bg-fl-raised rounded-[1px] transition"
            title="Stop & Rewind"
          >
            <Square className="w-3 h-3" />
          </button>
          <button
            onClick={onToggleRecord}
            className={`w-7 h-7 flex items-center justify-center rounded-[1px] transition ${
              isRecording
                ? "bg-fl-crimson text-white animate-pulse"
                : "bg-fl-surface text-fl-crimson hover:bg-fl-raised"
            }`}
            title="Record / Capture Arm"
          >
            <Radio className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* LCD Time & BPM */}
        <div className="flex items-center gap-1.5 bg-fl-chassis border border-fl-border px-2 py-1 rounded-[2px] font-mono">
          <div className="text-center border-r border-fl-border pr-2">
            <div className="text-[11px] font-bold text-fl-mint tabular-nums leading-none">
              {String(barNum).padStart(3, "0")}:{beatNum}:{stepNum}
            </div>
            <div className="text-[9px] text-fl-muted tabular-nums mt-0.5">
              {String(mins).padStart(2, "0")}:{String(secs).padStart(2, "0")}
            </div>
          </div>
          <div
            onMouseDown={handleBpmMouseDown}
            onWheel={(e) => onBpmChange(Math.max(40, Math.min(250, bpm + (e.deltaY < 0 ? 1 : -1))))}
            className="cursor-ns-resize px-1 text-center group"
            title="Przeciągnij w górę/dół lub użyj scrolla, aby zmienić BPM"
          >
            <div className="text-xs font-bold text-fl-orange tabular-nums leading-none group-hover:text-fl-amber">
              {bpm.toFixed(0)}
            </div>
            <div className="text-[8px] uppercase text-fl-muted tracking-widest mt-0.5">
              BPM
            </div>
          </div>
          <div className="hidden md:block border-l border-fl-border pl-2 text-center">
            <div className="text-[10px] font-bold text-fl-text leading-none">
              {selectedKey} {selectedScale}
            </div>
            <div className="text-[8px] text-fl-muted uppercase mt-0.5">Scale</div>
          </div>
        </div>
      </div>

      {/* View Switcher */}
      <nav className="hidden lg:flex items-center bg-fl-chassis border border-fl-border rounded-[2px] p-0.5 gap-0.5">
        {views.map((v) => (
          <button
            key={v.id}
            onClick={() => onViewChange(v.id)}
            className={`px-2 py-1 text-[11px] font-medium flex items-center gap-1 rounded-[1px] transition ${
              activeView === v.id
                ? "bg-fl-raised text-fl-orange border border-fl-borderLight"
                : "text-fl-muted hover:text-fl-text"
            }`}
          >
            {v.icon}
            <span>{v.label}</span>
          </button>
        ))}
      </nav>

      {/* Meters + FL Export + AI Arrange */}
      <div className="flex items-center gap-1.5">
        <div className="hidden xl:flex items-center gap-2 bg-fl-chassis border border-fl-border px-2 py-1 rounded-[2px] font-mono text-[10px]">
          <div className="flex items-center gap-1 text-fl-muted" title="CPU / RAM">
            <Cpu className="w-3 h-3 text-fl-orange" />
            <span className="tabular-nums text-fl-text">{cpuPercent.toFixed(0)}%</span>
            <span className="text-fl-border">|</span>
            <span className="tabular-nums text-fl-muted">{ramPercent.toFixed(0)}%</span>
          </div>
          <div className="border-l border-fl-border pl-2 flex items-center gap-1.5" title="Master Loudness">
            <span className="text-fl-mint tabular-nums">{lufs.toFixed(1)} LUFS</span>
            <span className="text-fl-amber tabular-nums">{peakDb.toFixed(1)} dB</span>
          </div>
        </div>

        <button
          onClick={onPreviewMasterWav}
          className="px-2 py-1.5 bg-fl-surface hover:bg-fl-raised border border-fl-border text-[11px] font-medium text-fl-text rounded-[2px] flex items-center gap-1 transition"
          title="Renderuj i odsłuchaj przez Pedalboard VST3 + Mastering FX"
        >
          <Volume2 className="w-3.5 h-3.5 text-fl-mint" />
          <span className="hidden sm:inline">VST3 Render</span>
        </button>

        <button
          onClick={() => onOpenAiModal("bridge")}
          className="px-2 py-1.5 bg-fl-surface hover:bg-fl-raised border border-fl-border text-[11px] font-medium text-fl-text rounded-[2px] flex items-center gap-1 transition"
          title="FL Studio MIDI Bridge & Paczka Export"
        >
          <Download className="w-3.5 h-3.5 text-fl-amber" />
          <span className="hidden md:inline">FL Bridge</span>
        </button>

        <button
          onClick={onQuickExportFl}
          disabled={isBusy}
          className="px-2 py-1.5 bg-fl-surface hover:bg-fl-raised border border-fl-border text-[11px] font-medium text-fl-text rounded-[2px] hidden sm:flex items-center gap-1 transition disabled:opacity-50"
          title="Szybki eksport .mid + stemów .wav do FL Studio"
        >
          <span>Export FL</span>
        </button>

        <button
          onClick={() => onOpenAiModal("arrange")}
          disabled={isBusy}
          className="px-2.5 py-1.5 bg-fl-orange hover:bg-amber-500 text-fl-chassis font-bold text-[11px] rounded-[2px] flex items-center gap-1 shadow-sm transition disabled:opacity-60"
        >
          <Sparkles className="w-3.5 h-3.5" />
          <span>{isBusy ? "Przetwarzanie..." : "AI Arrange"}</span>
        </button>
      </div>
    </header>
  );
};
