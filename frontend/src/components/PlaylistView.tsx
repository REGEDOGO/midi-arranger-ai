import React, { useRef, useState } from "react";
import { AudioWaveform, Copy, ListMusic, Sparkles, Trash2 } from "lucide-react";
import type { PlaylistClip, SongSection } from "../types";

interface PlaylistViewProps {
  clips: PlaylistClip[];
  sections: SongSection[];
  selectedSectionId: string | null;
  totalBars: number;
  currentBeat: number;
  isPlaying: boolean;
  onSelectSection: (section: SongSection) => void;
  onUpdateClip: (id: string, patch: Partial<PlaylistClip>) => void;
  onDuplicateClip: (clip: PlaylistClip) => void;
  onDeleteClip: (id: string) => void;
  onSeekBeat: (beat: number) => void;
  onDropMidi: (path: string) => void;
  onApplyChordPreset: (mood: string, scale: string) => void;
  onAiExtendSection: (section: SongSection) => void;
}

const LANE_COUNT = 8;
const BAR_WIDTH = 56;
const LANE_HEIGHT = 44;

export const PlaylistView: React.FC<PlaylistViewProps> = ({
  clips,
  sections,
  selectedSectionId,
  totalBars,
  currentBeat,
  onSelectSection,
  onUpdateClip,
  onDuplicateClip,
  onDeleteClip,
  onSeekBeat,
  onDropMidi,
  onApplyChordPreset,
  onAiExtendSection,
}) => {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const [draggingId, setDraggingId] = useState<string | null>(null);

  const visibleBars = Math.max(16, totalBars);
  const gridWidth = visibleBars * BAR_WIDTH;
  const playheadX = (currentBeat / 4) * BAR_WIDTH;

  const startDragMove = (e: React.MouseEvent, clip: PlaylistClip) => {
    e.stopPropagation();
    setDraggingId(clip.id);
    const startX = e.clientX;
    const startY = e.clientY;
    const origBar = clip.start_bar;
    const origLane = clip.track_index;

    const onMove = (mv: MouseEvent) => {
      const deltaBars = Math.round(((mv.clientX - startX) / BAR_WIDTH) * 2) / 2;
      const deltaLanes = Math.round((mv.clientY - startY) / LANE_HEIGHT);
      onUpdateClip(clip.id, {
        start_bar: Math.max(0, Math.min(visibleBars - 1, origBar + deltaBars)),
        track_index: Math.max(0, Math.min(LANE_COUNT - 1, origLane + deltaLanes)),
      });
    };
    const onUp = () => {
      setDraggingId(null);
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  const startResize = (e: React.MouseEvent, clip: PlaylistClip) => {
    e.stopPropagation();
    const startX = e.clientX;
    const origDur = clip.duration_bars;

    const onMove = (mv: MouseEvent) => {
      const deltaBars = Math.round(((mv.clientX - startX) / BAR_WIDTH) * 2) / 2;
      onUpdateClip(clip.id, {
        duration_bars: Math.max(0.5, Math.min(visibleBars - clip.start_bar, origDur + deltaBars)),
      });
    };
    const onUp = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    const raw = e.dataTransfer.getData("application/x-fl-browser");
    if (!raw) return;
    try {
      const parsed = JSON.parse(raw);
      if (parsed.type === "midi" && parsed.path) {
        onDropMidi(parsed.path);
      } else if (parsed.type === "chord_preset") {
        onApplyChordPreset(parsed.mood, parsed.scale);
      }
    } catch {
      // ignore
    }
  };

  return (
    <section
      className="bg-fl-panel border border-fl-border rounded-[2px] flex flex-col overflow-hidden h-full"
      onDragOver={(e) => e.preventDefault()}
      onDrop={handleDrop}
    >
      {/* Header */}
      <div className="h-7 px-2.5 bg-fl-surface border-b border-fl-border flex items-center justify-between shrink-0">
        <div className="flex items-center gap-2">
          <ListMusic className="w-3.5 h-3.5 text-fl-orange" />
          <span className="text-[11px] font-bold uppercase tracking-wider text-fl-text">
            Playlist — Wielościeżkowa Oś Czasu
          </span>
          <span className="text-[10px] text-fl-muted hidden md:inline">
            (Kliknij sekcję Intro/Verse/Hook, aby użyć jako kontekst dla AI)
          </span>
        </div>
        {selectedSectionId && (
          <button
            onClick={() => {
              const sec = sections.find((s) => s.id === selectedSectionId);
              if (sec) onAiExtendSection(sec);
            }}
            className="px-2 py-0.5 bg-fl-orange/20 hover:bg-fl-orange/30 border border-fl-orange/50 text-fl-orange text-[10px] font-semibold rounded-[2px] flex items-center gap-1"
          >
            <Sparkles className="w-3 h-3" />
            <span>AI Rozwiń Sekcję</span>
          </button>
        )}
      </div>

      {/* Main Split: Lane Labels + Scrollable Timeline */}
      <div className="flex flex-1 overflow-hidden">
        {/* Left Track Headers */}
        <div className="w-28 bg-fl-chassis border-r border-fl-border shrink-0 flex flex-col">
          <div className="h-11 border-b border-fl-border px-2 flex items-center text-[9px] font-bold uppercase text-fl-muted">
            Sekcje / Ścieżki
          </div>
          <div className="flex-1 overflow-hidden">
            {Array.from({ length: LANE_COUNT }, (_, laneIdx) => (
              <div
                key={laneIdx}
                style={{ height: LANE_HEIGHT }}
                className="border-b border-fl-border/70 px-2 flex items-center justify-between text-[10px] text-fl-muted bg-fl-panel/60"
              >
                <span className="font-semibold text-fl-text">Track {laneIdx + 1}</span>
                <span className="text-[9px] font-mono text-fl-muted">
                  {laneIdx < 4 ? "MIDI" : "STEM"}
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* Timeline Grid */}
        <div ref={scrollRef} className="flex-1 overflow-x-auto overflow-y-auto relative bg-[#181c22]">
          <div style={{ width: gridWidth }} className="relative min-h-full">
            {/* Sections Row */}
            <div className="h-6 bg-fl-chassis border-b border-fl-border relative">
              {sections.map((sec) => {
                const isActive = sec.id === selectedSectionId;
                return (
                  <button
                    key={sec.id}
                    onClick={() => onSelectSection(sec)}
                    style={{
                      left: sec.start_bar * BAR_WIDTH,
                      width: (sec.end_bar - sec.start_bar) * BAR_WIDTH,
                      borderBottomColor: sec.color,
                    }}
                    className={`absolute top-0 bottom-0 border-r border-fl-border border-b-2 px-1.5 text-left text-[10px] font-bold flex items-center justify-between transition ${
                      isActive
                        ? "bg-fl-raised text-white"
                        : "bg-fl-panel/80 text-fl-muted hover:text-fl-text"
                    }`}
                  >
                    <span>{sec.label}</span>
                    <span className="text-[8px] font-mono opacity-75">
                      {sec.start_bar + 1}-{sec.end_bar}
                    </span>
                  </button>
                );
              })}
            </div>

            {/* Bar Ruler */}
            <div
              className="h-5 bg-fl-panel border-b border-fl-border relative cursor-pointer"
              onClick={(e) => {
                const rect = e.currentTarget.getBoundingClientRect();
                const x = e.clientX - rect.left;
                const beat = Math.max(0, Math.floor((x / BAR_WIDTH) * 4));
                onSeekBeat(beat);
              }}
            >
              {Array.from({ length: visibleBars }, (_, barIdx) => (
                <div
                  key={barIdx}
                  style={{ left: barIdx * BAR_WIDTH, width: BAR_WIDTH }}
                  className="absolute top-0 bottom-0 border-r border-fl-border/60 px-1 text-[9px] font-mono text-fl-muted flex items-center"
                >
                  {barIdx + 1}
                </div>
              ))}
            </div>

            {/* Lanes & Clips */}
            <div className="relative" style={{ height: LANE_COUNT * LANE_HEIGHT }}>
              {/* Vertical Bar & Beat Grid Lines */}
              {Array.from({ length: visibleBars }, (_, barIdx) => (
                <div
                  key={barIdx}
                  style={{ left: barIdx * BAR_WIDTH, width: BAR_WIDTH }}
                  className="absolute top-0 bottom-0 border-r border-fl-border/40 pointer-events-none"
                >
                  <div className="h-full w-1/2 border-r border-fl-border/15" />
                </div>
              ))}

              {/* Horizontal Lane Separators */}
              {Array.from({ length: LANE_COUNT }, (_, laneIdx) => (
                <div
                  key={laneIdx}
                  style={{ top: laneIdx * LANE_HEIGHT, height: LANE_HEIGHT }}
                  className={`absolute left-0 right-0 border-b border-fl-border/50 pointer-events-none ${
                    laneIdx % 2 === 1 ? "bg-white/[0.015]" : ""
                  }`}
                />
              ))}

              {/* Clips */}
              {clips.map((clip) => (
                <div
                  key={clip.id}
                  onMouseDown={(e) => startDragMove(e, clip)}
                  style={{
                    left: clip.start_bar * BAR_WIDTH + 1,
                    top: clip.track_index * LANE_HEIGHT + 2,
                    width: Math.max(24, clip.duration_bars * BAR_WIDTH - 2),
                    height: LANE_HEIGHT - 4,
                    borderColor: clip.color,
                  }}
                  className={`absolute rounded-[2px] border bg-fl-surface/95 overflow-hidden group cursor-move flex flex-col justify-between ${
                    draggingId === clip.id ? "ring-1 ring-fl-orange z-20" : "z-10"
                  }`}
                >
                  {/* Clip Header */}
                  <div
                    className="h-4 px-1.5 flex items-center justify-between text-[9px] font-bold text-fl-chassis shrink-0"
                    style={{ backgroundColor: clip.color }}
                  >
                    <span className="truncate flex items-center gap-1">
                      {clip.kind === "stem" && <AudioWaveform className="w-2.5 h-2.5" />}
                      {clip.name}
                    </span>
                    <div className="hidden group-hover:flex items-center gap-0.5">
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onDuplicateClip(clip);
                        }}
                        className="p-0.5 hover:bg-black/20 rounded-[1px]"
                        title="Duplikuj klip"
                      >
                        <Copy className="w-2.5 h-2.5" />
                      </button>
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onDeleteClip(clip.id);
                        }}
                        className="p-0.5 hover:bg-black/20 rounded-[1px]"
                        title="Usuń klip"
                      >
                        <Trash2 className="w-2.5 h-2.5" />
                      </button>
                    </div>
                  </div>

                  {/* Mini Waveform / Pattern Preview */}
                  <div className="flex-1 px-1 flex items-center gap-[1px] overflow-hidden">
                    {(clip.waveform && clip.waveform.length > 0
                      ? clip.waveform.slice(0, 32)
                      : [0.4, 0.8, 0.5, 0.9, 0.3, 0.7, 0.6, 0.9, 0.4, 0.75, 0.5, 0.85]
                    ).map((amp, i) => (
                      <div
                        key={i}
                        className="flex-1 rounded-[0.5px] opacity-75"
                        style={{
                          height: `${Math.max(18, Math.round(amp * 92))}%`,
                          backgroundColor: clip.color,
                        }}
                      />
                    ))}
                  </div>

                  {/* Right Trim / Resize Handle */}
                  <div
                    onMouseDown={(e) => startResize(e, clip)}
                    className="absolute top-0 right-0 bottom-0 w-1.5 cursor-ew-resize hover:bg-white/40"
                    title="Przeciągnij, aby przyciąć/rozciągnąć klip"
                  />
                </div>
              ))}

              {/* Playhead */}
              <div
                style={{ left: playheadX }}
                className="absolute top-0 bottom-0 w-[2px] bg-fl-mint shadow-[0_0_8px_#00e5a8] pointer-events-none z-30"
              />
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
