import React from "react";
import { Piano, Plus, Volume2 } from "lucide-react";
import type { DawTrack, VST3Plugin } from "../types";

interface ChannelRackProps {
  tracks: DawTrack[];
  selectedChannelId: string;
  currentStep: number;
  isPlaying: boolean;
  plugins: VST3Plugin[];
  onSelectChannel: (id: string) => void;
  onOpenPianoRoll: (id: string) => void;
  onToggleMute: (id: string) => void;
  onToggleSolo: (id: string) => void;
  onUpdateTrack: (id: string, patch: Partial<DawTrack>) => void;
  onToggleStep: (id: string, stepIndex: number) => void;
  onAssignVst3: (channelId: string, pluginId: string) => void;
  onAddChannel: () => void;
  onDropMidi: (path: string) => void;
}

export const ChannelRack: React.FC<ChannelRackProps> = ({
  tracks,
  selectedChannelId,
  currentStep,
  isPlaying,
  plugins,
  onSelectChannel,
  onOpenPianoRoll,
  onToggleMute,
  onToggleSolo,
  onUpdateTrack,
  onToggleStep,
  onAssignVst3,
  onAddChannel,
  onDropMidi,
}) => {
  const instruments = plugins.filter((p) => p.category === "instrument");

  const handleTrackDrop = (e: React.DragEvent, channelId: string) => {
    e.preventDefault();
    const raw = e.dataTransfer.getData("application/x-fl-browser");
    if (!raw) return;
    try {
      const parsed = JSON.parse(raw);
      if (parsed.type === "plugin" && parsed.plugin?.id) {
        onAssignVst3(channelId, parsed.plugin.id);
      } else if (parsed.type === "midi" && parsed.path) {
        onDropMidi(parsed.path);
      }
    } catch {
      // ignore invalid drag payload
    }
  };

  return (
    <section
      className="bg-fl-panel border border-fl-border rounded-[2px] flex flex-col overflow-hidden"
      onDragOver={(e) => e.preventDefault()}
    >
      {/* Window Header */}
      <div className="h-7 px-2.5 bg-fl-surface border-b border-fl-border flex items-center justify-between shrink-0">
        <div className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-fl-mint" />
          <span className="text-[11px] font-bold uppercase tracking-wider text-fl-text">
            Channel Rack & Step Sequencer
          </span>
          <span className="text-[10px] font-mono text-fl-muted">
            ({tracks.length} kanałów)
          </span>
        </div>
        <button
          onClick={onAddChannel}
          className="px-2 py-0.5 bg-fl-raised hover:bg-fl-borderLight border border-fl-border text-[10px] font-semibold text-fl-text rounded-[2px] flex items-center gap-1 transition"
        >
          <Plus className="w-3 h-3 text-fl-orange" />
          <span>Dodaj kanał</span>
        </button>
      </div>

      {/* Rows */}
      <div className="overflow-x-auto overflow-y-auto p-1.5 space-y-1">
        {tracks.map((track) => {
          const isSelected = track.id === selectedChannelId;
          return (
            <div
              key={track.id}
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => handleTrackDrop(e, track.id)}
              onClick={() => onSelectChannel(track.id)}
              className={`flex items-center gap-2 px-1.5 py-1 rounded-[2px] border transition ${
                isSelected
                  ? "bg-fl-raised border-fl-orange/70"
                  : "bg-fl-surface/70 border-fl-border hover:border-fl-borderLight"
              }`}
            >
              {/* Mute LED + Solo */}
              <div className="flex items-center gap-1 shrink-0">
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    onToggleMute(track.id);
                  }}
                  className={`w-3.5 h-3.5 rounded-full border transition ${
                    !track.muted
                      ? "bg-fl-mint border-emerald-300 shadow-[0_0_6px_rgba(0,229,168,0.6)]"
                      : "bg-fl-chassis border-fl-border"
                  }`}
                  title={track.muted ? "Unmute" : "Mute"}
                />
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    onToggleSolo(track.id);
                  }}
                  className={`w-4 h-4 text-[9px] font-bold rounded-[1px] border ${
                    track.solo
                      ? "bg-fl-amber text-fl-chassis border-amber-300"
                      : "bg-fl-chassis text-fl-muted border-fl-border hover:text-fl-text"
                  }`}
                  title="Solo"
                >
                  S
                </button>
              </div>

              {/* Pan & Volume Controls */}
              <div className="flex items-center gap-1.5 shrink-0 bg-fl-chassis px-1.5 py-0.5 border border-fl-border rounded-[2px]">
                <div className="flex flex-col items-center w-10" title={`Pan: ${Math.round(track.pan * 100)}%`}>
                  <input
                    type="range"
                    min={-1}
                    max={1}
                    step={0.05}
                    value={track.pan}
                    onClick={(e) => e.stopPropagation()}
                    onChange={(e) =>
                      onUpdateTrack(track.id, { pan: parseFloat(e.target.value) })
                    }
                    className="fl-slider w-10"
                  />
                  <span className="text-[8px] font-mono text-fl-muted">PAN</span>
                </div>
                <div className="flex flex-col items-center w-12" title={`Volume: ${Math.round(track.volume * 100)}%`}>
                  <input
                    type="range"
                    min={0}
                    max={1.25}
                    step={0.05}
                    value={track.volume}
                    onClick={(e) => e.stopPropagation()}
                    onChange={(e) =>
                      onUpdateTrack(track.id, { volume: parseFloat(e.target.value) })
                    }
                    className="fl-slider w-12"
                  />
                  <span className="text-[8px] font-mono text-fl-muted flex items-center gap-0.5">
                    <Volume2 className="w-2.5 h-2.5" /> VOL
                  </span>
                </div>
              </div>

              {/* Channel Pill + VST3 & MIDI Port */}
              <div className="flex items-center gap-1.5 w-60 shrink-0">
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    onOpenPianoRoll(track.id);
                  }}
                  className="flex-1 min-w-0 h-7 px-2 bg-fl-chassis hover:bg-fl-panel border border-fl-border rounded-[2px] flex items-center justify-between gap-1 text-left"
                  style={{ borderLeftWidth: "3px", borderLeftColor: track.color }}
                  title="Kliknij, aby otworzyć w Piano Roll"
                >
                  <span className="text-[11px] font-semibold text-fl-text truncate">
                    {track.name}
                  </span>
                  <Piano className="w-3 h-3 text-fl-muted shrink-0" />
                </button>

                <select
                  value={track.vst3_plugin_id}
                  onClick={(e) => e.stopPropagation()}
                  onChange={(e) => onAssignVst3(track.id, e.target.value)}
                  className="w-24 h-7 bg-fl-chassis border border-fl-border rounded-[2px] px-1 text-[9px] text-fl-muted focus:text-fl-text focus:border-fl-orange outline-none"
                  title="Przypisana wtyczka VST3 / Synth"
                >
                  {instruments.map((inst) => (
                    <option key={inst.id} value={inst.id}>
                      {inst.name}
                    </option>
                  ))}
                </select>

                <select
                  value={track.midi_channel}
                  onClick={(e) => e.stopPropagation()}
                  onChange={(e) =>
                    onUpdateTrack(track.id, { midi_channel: parseInt(e.target.value, 10) })
                  }
                  className="w-12 h-7 bg-fl-chassis border border-fl-border rounded-[2px] px-1 text-[9px] font-mono text-fl-amber outline-none"
                  title="Kanał MIDI portu FL Studio (1-16)"
                >
                  {Array.from({ length: 16 }, (_, idx) => idx + 1).map((ch) => (
                    <option key={ch} value={ch}>
                      CH{ch}
                    </option>
                  ))}
                </select>
              </div>

              {/* 16-Step Sequencer Grid (alternating 4-step Grey / Burgundy blocks) */}
              <div className="flex items-center gap-1 shrink-0">
                {Array.from({ length: 4 }, (_, groupIdx) => {
                  const isBurgundy = groupIdx % 2 === 1;
                  return (
                    <div key={groupIdx} className="flex items-center gap-0.5">
                      {Array.from({ length: 4 }, (_, subIdx) => {
                        const stepIdx = groupIdx * 4 + subIdx;
                        const active = Boolean(track.steps[stepIdx]);
                        const isPlayhead = isPlaying && currentStep === stepIdx;
                        return (
                          <button
                            key={stepIdx}
                            onClick={(e) => {
                              e.stopPropagation();
                              onToggleStep(track.id, stepIdx);
                            }}
                            className={`w-5 h-7 rounded-[2px] border relative transition ${
                              active
                                ? "bg-fl-orange border-amber-300 shadow-[inset_0_1px_0_rgba(255,255,255,0.35)]"
                                : isBurgundy
                                ? "bg-fl-stepBurgundy border-[#614149] hover:brightness-125"
                                : "bg-fl-stepGrey border-[#4c5566] hover:brightness-125"
                            }`}
                            title={`Krok ${stepIdx + 1}`}
                          >
                            {isPlayhead && (
                              <span className="absolute -bottom-1 left-1/2 -translate-x-1/2 w-2 h-1 rounded-full bg-fl-mint shadow-[0_0_6px_#00e5a8]" />
                            )}
                          </button>
                        );
                      })}
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
};
