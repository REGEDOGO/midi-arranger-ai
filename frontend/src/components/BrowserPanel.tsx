import React, { useState } from "react";
import {
  AudioWaveform,
  Cpu,
  FileAudio,
  FolderOpen,
  Layers,
  Music,
  Plug,
  RefreshCw,
  Search,
  Sparkles,
  Wand2,
} from "lucide-react";
import type { BrowserItems } from "../types";

interface BrowserPanelProps {
  items: BrowserItems;
  bpm: number;
  isBusy: boolean;
  onRefresh: () => void;
  onRescanVst3: () => void;
  onLoadMidi: (path: string) => void;
  onApplyChordPreset: (mood: string, scale: string) => void;
  onSeparateStems: (file: File | null, useDemo: boolean) => void;
  onAudioToMidi: (file: File | null, useAsSeed: boolean, useDemo: boolean) => void;
  onOpenTrainer: () => void;
}

type BrowserTab = "midi" | "chords" | "plugins" | "ai";

export const BrowserPanel: React.FC<BrowserPanelProps> = ({
  items,
  isBusy,
  onRefresh,
  onRescanVst3,
  onLoadMidi,
  onApplyChordPreset,
  onSeparateStems,
  onAudioToMidi,
  onOpenTrainer,
}) => {
  const [tab, setTab] = useState<BrowserTab>("plugins");
  const [query, setQuery] = useState("");
  const [seedFromAudio, setSeedFromAudio] = useState(true);

  const q = query.trim().toLowerCase();

  return (
    <aside className="w-64 bg-fl-panel border-r border-fl-border flex flex-col shrink-0 h-full overflow-hidden">
      {/* Header */}
      <div className="h-8 px-2.5 bg-fl-surface border-b border-fl-border flex items-center justify-between">
        <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-fl-text">
          <FolderOpen className="w-3.5 h-3.5 text-fl-orange" />
          <span>Browser</span>
        </div>
        <button
          onClick={onRefresh}
          className="p-1 text-fl-muted hover:text-fl-orange transition"
          title="Odśwież zasoby"
        >
          <RefreshCw className="w-3 h-3" />
        </button>
      </div>

      {/* Tabs */}
      <div className="grid grid-cols-4 bg-fl-chassis border-b border-fl-border p-0.5 gap-0.5 text-[10px] font-semibold">
        {[
          { id: "plugins" as const, label: "VST3", icon: <Plug className="w-3 h-3" /> },
          { id: "midi" as const, label: "MIDI", icon: <Music className="w-3 h-3" /> },
          { id: "chords" as const, label: "Akordy", icon: <Layers className="w-3 h-3" /> },
          { id: "ai" as const, label: "AI Lab", icon: <Sparkles className="w-3 h-3" /> },
        ].map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            className={`py-1 px-1 flex items-center justify-center gap-1 rounded-[1px] transition ${
              tab === t.id
                ? "bg-fl-raised text-fl-orange border border-fl-borderLight"
                : "text-fl-muted hover:text-fl-text"
            }`}
          >
            {t.icon}
            <span>{t.label}</span>
          </button>
        ))}
      </div>

      {/* Search */}
      <div className="p-1.5 border-b border-fl-border bg-fl-panel">
        <div className="relative">
          <Search className="w-3 h-3 text-fl-muted absolute left-2 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Szukaj wtyczek, MIDI, presetów..."
            className="w-full bg-fl-chassis border border-fl-border rounded-[2px] pl-6 pr-2 py-1 text-[11px] text-fl-text placeholder-fl-muted focus:outline-none focus:border-fl-orange"
          />
        </div>
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-auto p-1.5 space-y-1.5 text-[11px]">
        {tab === "plugins" && (
          <>
            <button
              onClick={onRescanVst3}
              disabled={isBusy}
              className="w-full py-1 px-2 bg-fl-surface hover:bg-fl-raised border border-fl-border rounded-[2px] text-[10px] font-semibold text-fl-mint flex items-center justify-center gap-1.5 transition"
            >
              <RefreshCw className="w-3 h-3" />
              <span>Skanuj systemowe VST3</span>
            </button>
            <div className="text-[9px] uppercase tracking-wider text-fl-muted px-1 pt-1">
              Przeciągnij na Channel Rack / Mixer
            </div>
            {items.plugins
              .filter((p) => !q || p.name.toLowerCase().includes(q) || p.category.includes(q))
              .map((plugin) => (
                <div
                  key={plugin.id}
                  draggable
                  onDragStart={(e) => {
                    e.dataTransfer.setData(
                      "application/x-fl-browser",
                      JSON.stringify({ type: "plugin", plugin })
                    );
                  }}
                  className="p-1.5 bg-fl-surface hover:bg-fl-raised border border-fl-border rounded-[2px] cursor-grab active:cursor-grabbing flex items-center justify-between gap-1 group"
                >
                  <div className="min-w-0">
                    <div className="font-medium text-fl-text truncate group-hover:text-fl-orange">
                      {plugin.name}
                    </div>
                    <div className="text-[9px] text-fl-muted truncate">
                      {plugin.format} • {plugin.vendor}
                    </div>
                  </div>
                  <span
                    className={`text-[9px] px-1 py-0.5 rounded-[1px] font-mono uppercase shrink-0 ${
                      plugin.category === "instrument"
                        ? "bg-fl-orange/20 text-fl-orange"
                        : "bg-fl-mint/15 text-fl-mint"
                    }`}
                  >
                    {plugin.category === "instrument" ? "INST" : "FX"}
                  </span>
                </div>
              ))}
          </>
        )}

        {tab === "midi" && (
          <>
            <div className="text-[9px] uppercase tracking-wider text-fl-muted px-1">
              Pliki MIDI (raw_midi & outputs)
            </div>
            {items.midi_files.length === 0 ? (
              <div className="p-2 bg-fl-chassis border border-fl-border rounded-[2px] text-[10px] text-fl-muted">
                Brak plików `.mid`. Kliknij <b>AI Arrange</b> aby wygenerować nowy układ lub wrzuć MIDI do <code>data/raw_midi/</code>.
              </div>
            ) : (
              items.midi_files
                .filter((m) => !q || m.name.toLowerCase().includes(q))
                .map((m) => (
                  <div
                    key={m.path}
                    draggable
                    onDragStart={(e) => {
                      e.dataTransfer.setData(
                        "application/x-fl-browser",
                        JSON.stringify({ type: "midi", path: m.path, name: m.name })
                      );
                    }}
                    onClick={() => onLoadMidi(m.path)}
                    className="p-1.5 bg-fl-surface hover:bg-fl-raised border border-fl-border rounded-[2px] cursor-pointer flex items-center justify-between gap-1"
                  >
                    <div className="min-w-0">
                      <div className="font-medium text-fl-text truncate">{m.name}</div>
                      <div className="text-[9px] text-fl-muted">
                        {m.source} • {m.size_kb} KB
                      </div>
                    </div>
                    <span className="text-[9px] text-fl-orange font-mono">LOAD</span>
                  </div>
                ))
            )}
          </>
        )}

        {tab === "chords" && (
          <>
            <div className="text-[9px] uppercase tracking-wider text-fl-muted px-1">
              Smart Chord Presets (kliknij lub przeciągnij)
            </div>
            {items.chord_presets
              .filter((c) => !q || c.name.toLowerCase().includes(q))
              .map((preset) => (
                <div
                  key={preset.id}
                  draggable
                  onDragStart={(e) => {
                    e.dataTransfer.setData(
                      "application/x-fl-browser",
                      JSON.stringify({
                        type: "chord_preset",
                        mood: preset.name,
                        scale: preset.default_scale,
                      })
                    );
                  }}
                  onClick={() => onApplyChordPreset(preset.name, preset.default_scale)}
                  className="p-2 bg-fl-surface hover:bg-fl-raised border border-fl-border rounded-[2px] cursor-pointer space-y-1"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-bold text-fl-orange">{preset.name}</span>
                    <span className="text-[9px] font-mono text-fl-mint">
                      {preset.romans.join(" - ")}
                    </span>
                  </div>
                  <div className="text-[10px] text-fl-muted leading-snug">
                    {preset.description}
                  </div>
                </div>
              ))}
          </>
        )}

        {tab === "ai" && (
          <div className="space-y-2.5">
            {/* Checkpoints */}
            <div className="p-2 bg-fl-surface border border-fl-border rounded-[2px] space-y-1.5">
              <div className="flex items-center justify-between text-[10px] font-bold uppercase text-fl-text">
                <span className="flex items-center gap-1">
                  <Cpu className="w-3 h-3 text-fl-orange" /> Modele LlamaForCausalLM
                </span>
                <button
                  onClick={onOpenTrainer}
                  className="text-[10px] text-fl-mint hover:underline"
                >
                  Trenuj
                </button>
              </div>
              {items.checkpoints.length === 0 ? (
                <div className="text-[10px] text-fl-muted">
                  Brak zapisanych checkpointów w <code>checkpoints/</code> (aktywny tryb fallback + Smart Synth).
                </div>
              ) : (
                items.checkpoints.map((cp) => (
                  <div
                    key={cp.path}
                    className="px-1.5 py-1 bg-fl-chassis border border-fl-border rounded-[1px] text-[10px] font-mono text-fl-mint"
                  >
                    {cp.name}
                  </div>
                ))
              )}
            </div>

            {/* AI Stem Separator */}
            <div className="p-2 bg-fl-surface border border-fl-border rounded-[2px] space-y-1.5">
              <div className="flex items-center gap-1 text-[10px] font-bold uppercase text-fl-text">
                <AudioWaveform className="w-3.5 h-3.5 text-fl-mint" />
                <span>AI Stem Separator</span>
              </div>
              <p className="text-[10px] text-fl-muted">
                Rozdziel WAV/MP3 na 4 ścieżki: Vocals, Drums, Bass, Other i wrzuć na Playlistę.
              </p>
              <label className="block w-full py-1 px-2 bg-fl-chassis hover:bg-fl-raised border border-fl-border rounded-[2px] text-center cursor-pointer text-[10px] font-medium text-fl-text">
                <FileAudio className="w-3 h-3 inline mr-1 text-fl-orange" />
                Wgraj plik audio (WAV/MP3)
                <input
                  type="file"
                  accept=".wav,.mp3,.flac,.ogg"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0] ?? null;
                    if (f) onSeparateStems(f, false);
                  }}
                />
              </label>
              <button
                onClick={() => onSeparateStems(null, true)}
                disabled={isBusy}
                className="w-full py-1 px-2 bg-fl-mint/20 hover:bg-fl-mint/30 border border-fl-mint/40 text-fl-mint rounded-[2px] text-[10px] font-semibold transition"
              >
                Separuj aktualny układ na Stemy
              </button>
            </div>

            {/* Audio-to-MIDI */}
            <div className="p-2 bg-fl-surface border border-fl-border rounded-[2px] space-y-1.5">
              <div className="flex items-center gap-1 text-[10px] font-bold uppercase text-fl-text">
                <Wand2 className="w-3.5 h-3.5 text-fl-orange" />
                <span>Audio-to-MIDI Converter</span>
              </div>
              <label className="flex items-center gap-1.5 text-[10px] text-fl-muted cursor-pointer">
                <input
                  type="checkbox"
                  checked={seedFromAudio}
                  onChange={(e) => setSeedFromAudio(e.target.checked)}
                  className="accent-fl-orange"
                />
                <span>Użyj jako Seed dla AI Llama</span>
              </label>
              <label className="block w-full py-1 px-2 bg-fl-chassis hover:bg-fl-raised border border-fl-border rounded-[2px] text-center cursor-pointer text-[10px] font-medium text-fl-text">
                Transkrybuj plik audio
                <input
                  type="file"
                  accept=".wav,.mp3,.flac,.ogg"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0] ?? null;
                    if (f) onAudioToMidi(f, seedFromAudio, false);
                  }}
                />
              </label>
              <button
                onClick={() => onAudioToMidi(null, seedFromAudio, true)}
                disabled={isBusy}
                className="w-full py-1 px-2 bg-fl-orange/20 hover:bg-fl-orange/30 border border-fl-orange/40 text-fl-orange rounded-[2px] text-[10px] font-semibold transition"
              >
                Testuj Audio-to-MIDI (Demo)
              </button>
            </div>
          </div>
        )}
      </div>
    </aside>
  );
};
