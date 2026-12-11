import React, { useState } from "react";
import { Piano, Sparkles, Trash2, Wand2 } from "lucide-react";
import { audioEngine } from "../audioEngine";
import type { DawTrack, MidiNote } from "../types";

interface PianoRollViewProps {
  tracks: DawTrack[];
  selectedChannelId: string;
  totalBars: number;
  currentBeat: number;
  selectedKey: string;
  selectedScale: string;
  selectedMood: string;
  scalePitchClasses: number[];
  isBusy: boolean;
  onSelectChannel: (id: string) => void;
  onUpdateNotes: (channelId: string, notes: MidiNote[]) => void;
  onKeyScaleMoodChange: (key: string, scale: string, mood: string) => void;
  onGenerateChords: (bars: number) => void;
  onAiInpaint: (channelId: string, startBar: number, endBar: number) => void;
}

const MIN_PITCH = 36; // C2
const MAX_PITCH = 84; // C6
const ROW_HEIGHT = 14;
const BEAT_WIDTH = 44;
const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const BLACK_PITCH_CLASSES = new Set([1, 3, 6, 8, 10]);

function pitchLabel(pitch: number): string {
  const octave = Math.floor(pitch / 12) - 1;
  return `${NOTE_NAMES[pitch % 12]}${octave}`;
}

export const PianoRollView: React.FC<PianoRollViewProps> = ({
  tracks,
  selectedChannelId,
  totalBars,
  currentBeat,
  selectedKey,
  selectedScale,
  selectedMood,
  scalePitchClasses,
  isBusy,
  onSelectChannel,
  onUpdateNotes,
  onKeyScaleMoodChange,
  onGenerateChords,
  onAiInpaint,
}) => {
  const [inpaintStartBar, setInpaintStartBar] = useState(0);
  const [inpaintEndBar, setInpaintEndBar] = useState(4);
  const [selectedNoteId, setSelectedNoteId] = useState<string | null>(null);

  const activeTrack =
    tracks.find((t) => t.id === selectedChannelId) ?? tracks[0] ?? null;

  const numRows = MAX_PITCH - MIN_PITCH + 1;
  const visibleBars = Math.max(8, totalBars);
  const totalBeats = visibleBars * 4;
  const gridWidth = totalBeats * BEAT_WIDTH;
  const gridHeight = numRows * ROW_HEIGHT;

  const scaleSet = new Set(scalePitchClasses);
  const rootPc = NOTE_NAMES.indexOf(selectedKey);

  const handleGridClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!activeTrack) return;
    if ((e.target as HTMLElement).dataset.noteElement === "true") return;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    const beatRaw = x / BEAT_WIDTH;
    const startBeat = Math.max(0, Math.floor(beatRaw * 4) / 4); // snap to 16th
    const rowIdx = Math.floor(y / ROW_HEIGHT);
    const pitch = Math.max(MIN_PITCH, Math.min(MAX_PITCH, MAX_PITCH - rowIdx));

    const newNote: MidiNote = {
      id: `n_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      pitch,
      start_beat: startBeat,
      duration_beat: 0.5,
      velocity: 98,
    };
    audioEngine.auditionNote(pitch, activeTrack.is_drum, activeTrack.role);
    onUpdateNotes(activeTrack.id, [...activeTrack.notes, newNote]);
    setSelectedNoteId(newNote.id);
  };

  const handleNoteDrag = (e: React.MouseEvent, note: MidiNote) => {
    e.stopPropagation();
    if (!activeTrack) return;
    if (e.button === 2 || e.altKey) {
      onUpdateNotes(
        activeTrack.id,
        activeTrack.notes.filter((n) => n.id !== note.id)
      );
      return;
    }
    setSelectedNoteId(note.id);
    audioEngine.auditionNote(note.pitch, activeTrack.is_drum, activeTrack.role);

    const startX = e.clientX;
    const startY = e.clientY;
    const origBeat = note.start_beat;
    const origPitch = note.pitch;

    const onMove = (mv: MouseEvent) => {
      const deltaBeat = Math.round(((mv.clientX - startX) / BEAT_WIDTH) * 4) / 4;
      const deltaPitch = -Math.round((mv.clientY - startY) / ROW_HEIGHT);
      const nextBeat = Math.max(0, Math.min(totalBeats - 0.25, origBeat + deltaBeat));
      const nextPitch = Math.max(MIN_PITCH, Math.min(MAX_PITCH, origPitch + deltaPitch));
      onUpdateNotes(
        activeTrack.id,
        activeTrack.notes.map((n) =>
          n.id === note.id ? { ...n, start_beat: nextBeat, pitch: nextPitch } : n
        )
      );
    };
    const onUp = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  const handleNoteResize = (e: React.MouseEvent, note: MidiNote) => {
    e.stopPropagation();
    if (!activeTrack) return;
    const startX = e.clientX;
    const origDur = note.duration_beat;

    const onMove = (mv: MouseEvent) => {
      const deltaBeat = Math.round(((mv.clientX - startX) / BEAT_WIDTH) * 4) / 4;
      const nextDur = Math.max(0.25, Math.min(16, origDur + deltaBeat));
      onUpdateNotes(
        activeTrack.id,
        activeTrack.notes.map((n) =>
          n.id === note.id ? { ...n, duration_beat: nextDur } : n
        )
      );
    };
    const onUp = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  const handleVelocityDrag = (e: React.MouseEvent, note: MidiNote) => {
    e.stopPropagation();
    if (!activeTrack) return;
    const laneRect = e.currentTarget.parentElement?.getBoundingClientRect();
    if (!laneRect) return;

    const updateVel = (clientY: number) => {
      const ratio = 1 - Math.max(0, Math.min(1, (clientY - laneRect.top) / laneRect.height));
      const vel = Math.max(10, Math.min(127, Math.round(ratio * 127)));
      onUpdateNotes(
        activeTrack.id,
        activeTrack.notes.map((n) => (n.id === note.id ? { ...n, velocity: vel } : n))
      );
    };
    updateVel(e.clientY);

    const onMove = (mv: MouseEvent) => updateVel(mv.clientY);
    const onUp = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  return (
    <section className="bg-fl-panel border border-fl-border rounded-[2px] flex flex-col overflow-hidden h-full">
      {/* Piano Roll + Smart Chord Toolbar */}
      <div className="px-2.5 py-1.5 bg-fl-surface border-b border-fl-border flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2">
          <Piano className="w-3.5 h-3.5 text-fl-orange" />
          <span className="text-[11px] font-bold uppercase tracking-wider text-fl-text">
            Piano Roll
          </span>
          <select
            value={activeTrack?.id ?? ""}
            onChange={(e) => onSelectChannel(e.target.value)}
            className="bg-fl-chassis border border-fl-border rounded-[2px] px-2 py-0.5 text-[11px] font-semibold text-fl-orange outline-none"
          >
            {tracks.map((t) => (
              <option key={t.id} value={t.id}>
                {t.name} ({t.notes.length} nut)
              </option>
            ))}
          </select>
        </div>

        {/* Smart Chord & Scale Assistant Controls */}
        <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
          <span className="text-fl-muted font-semibold uppercase">Skala:</span>
          <select
            value={selectedKey}
            onChange={(e) => onKeyScaleMoodChange(e.target.value, selectedScale, selectedMood)}
            className="bg-fl-chassis border border-fl-border rounded-[2px] px-1.5 py-0.5 text-fl-mint font-mono"
          >
            {NOTE_NAMES.map((k) => (
              <option key={k} value={k}>
                {k}
              </option>
            ))}
          </select>
          <select
            value={selectedScale}
            onChange={(e) => onKeyScaleMoodChange(selectedKey, e.target.value, selectedMood)}
            className="bg-fl-chassis border border-fl-border rounded-[2px] px-1.5 py-0.5 text-fl-text"
          >
            {["Minor", "Major", "Dorian", "Phrygian", "Harmonic Minor", "Pentatonic Minor", "Blues"].map(
              (sc) => (
                <option key={sc} value={sc}>
                  {sc}
                </option>
              )
            )}
          </select>
          <select
            value={selectedMood}
            onChange={(e) => onKeyScaleMoodChange(selectedKey, selectedScale, e.target.value)}
            className="bg-fl-chassis border border-fl-border rounded-[2px] px-1.5 py-0.5 text-fl-amber"
          >
            {["Dark Trap", "Lo-Fi", "Pop", "Cinematic", "Synthwave", "Neo-Soul", "Drill"].map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
          <button
            onClick={() => onGenerateChords(4)}
            disabled={isBusy}
            className="px-2 py-0.5 bg-fl-mint/20 hover:bg-fl-mint/30 border border-fl-mint/50 text-fl-mint font-semibold rounded-[2px] flex items-center gap-1"
            title="Wygeneruj progresję akordów + automatyczny bas"
          >
            <Wand2 className="w-3 h-3" />
            <span>Akordy + Bas</span>
          </button>
        </div>

        {/* AI Complete / Variation Inpaint */}
        <div className="flex items-center gap-1.5 text-[10px]">
          <span className="text-fl-muted">Takty:</span>
          <input
            type="number"
            min={0}
            max={visibleBars - 1}
            value={inpaintStartBar}
            onChange={(e) => setInpaintStartBar(Math.max(0, parseInt(e.target.value || "0", 10)))}
            className="w-10 bg-fl-chassis border border-fl-border rounded-[2px] px-1 py-0.5 text-center font-mono text-fl-text"
          />
          <span className="text-fl-muted">→</span>
          <input
            type="number"
            min={1}
            max={visibleBars}
            value={inpaintEndBar}
            onChange={(e) => setInpaintEndBar(Math.max(inpaintStartBar + 1, parseInt(e.target.value || "4", 10)))}
            className="w-10 bg-fl-chassis border border-fl-border rounded-[2px] px-1 py-0.5 text-center font-mono text-fl-text"
          />
          <button
            onClick={() => activeTrack && onAiInpaint(activeTrack.id, inpaintStartBar, inpaintEndBar)}
            disabled={isBusy || !activeTrack}
            className="px-2 py-0.5 bg-fl-orange hover:bg-amber-500 text-fl-chassis font-bold rounded-[2px] flex items-center gap-1 transition disabled:opacity-50"
          >
            <Sparkles className="w-3 h-3" />
            <span>AI Complete / Variation</span>
          </button>
          {selectedNoteId && activeTrack && (
            <button
              onClick={() => {
                onUpdateNotes(
                  activeTrack.id,
                  activeTrack.notes.filter((n) => n.id !== selectedNoteId)
                );
                setSelectedNoteId(null);
              }}
              className="p-1 bg-fl-crimson/20 text-fl-crimson rounded-[2px]"
              title="Usuń zaznaczoną nutę (lub PPM na nucie)"
            >
              <Trash2 className="w-3 h-3" />
            </button>
          )}
        </div>
      </div>

      {/* Scrollable Piano Keyboard + Grid */}
      <div className="flex-1 overflow-auto relative flex flex-col">
        <div className="flex flex-1 min-h-0">
          {/* Vertical Piano Keys */}
          <div className="w-14 bg-fl-chassis border-r border-fl-border shrink-0 sticky left-0 z-20">
            <div className="h-5 bg-fl-panel border-b border-fl-border text-[8px] font-mono text-fl-muted flex items-center justify-center">
              PITCH
            </div>
            {Array.from({ length: numRows }, (_, rowIdx) => {
              const pitch = MAX_PITCH - rowIdx;
              const pc = pitch % 12;
              const isBlack = BLACK_PITCH_CLASSES.has(pc);
              const inScale = scaleSet.has(pc);
              const isRoot = pc === rootPc;
              return (
                <button
                  key={pitch}
                  onClick={() =>
                    audioEngine.auditionNote(
                      pitch,
                      activeTrack?.is_drum ?? false,
                      activeTrack?.role ?? "lead"
                    )
                  }
                  style={{ height: ROW_HEIGHT }}
                  className={`w-full border-b border-fl-border/40 px-1 flex items-center justify-between text-[8px] font-mono transition ${
                    isBlack
                      ? "bg-[#191d24] text-fl-muted hover:bg-fl-raised"
                      : "bg-[#cfd6e0] text-[#14171c] font-bold hover:bg-white"
                  }`}
                >
                  <span>{pc === 0 || isRoot ? pitchLabel(pitch) : ""}</span>
                  {inScale && (
                    <span
                      className={`w-1.5 h-1.5 rounded-full ${
                        isRoot ? "bg-fl-orange" : "bg-fl-mint/70"
                      }`}
                    />
                  )}
                </button>
              );
            })}
          </div>

          {/* Note Grid */}
          <div style={{ width: gridWidth }} className="relative shrink-0">
            {/* Beat Ruler */}
            <div className="h-5 bg-fl-panel border-b border-fl-border relative sticky top-0 z-10">
              {Array.from({ length: visibleBars }, (_, barIdx) => (
                <div
                  key={barIdx}
                  style={{ left: barIdx * 4 * BEAT_WIDTH, width: 4 * BEAT_WIDTH }}
                  className="absolute top-0 bottom-0 border-r border-fl-border text-[9px] font-mono text-fl-text px-1 flex items-center"
                >
                  Bar {barIdx + 1}
                </div>
              ))}
              {/* Highlighted Inpaint Span */}
              <div
                style={{
                  left: inpaintStartBar * 4 * BEAT_WIDTH,
                  width: Math.max(1, inpaintEndBar - inpaintStartBar) * 4 * BEAT_WIDTH,
                }}
                className="absolute top-0 bottom-0 bg-fl-orange/20 border-x border-fl-orange pointer-events-none"
              />
            </div>

            {/* Interactive Canvas Rows + Notes */}
            <div
              onClick={handleGridClick}
              onContextMenu={(e) => e.preventDefault()}
              style={{ height: gridHeight, width: gridWidth }}
              className="relative cursor-crosshair"
            >
              {/* Scale Highlighting Rows */}
              {Array.from({ length: numRows }, (_, rowIdx) => {
                const pitch = MAX_PITCH - rowIdx;
                const pc = pitch % 12;
                const inScale = scaleSet.has(pc);
                const isRoot = pc === rootPc;
                return (
                  <div
                    key={pitch}
                    style={{ top: rowIdx * ROW_HEIGHT, height: ROW_HEIGHT }}
                    className={`absolute left-0 right-0 border-b border-fl-border/25 pointer-events-none ${
                      isRoot
                        ? "bg-fl-mint/[0.08]"
                        : inScale
                        ? "bg-[#242b36]"
                        : "bg-[#15181e]"
                    }`}
                  />
                );
              })}

              {/* Vertical Beat & Bar Grid */}
              {Array.from({ length: totalBeats }, (_, beatIdx) => (
                <div
                  key={beatIdx}
                  style={{ left: beatIdx * BEAT_WIDTH, width: BEAT_WIDTH }}
                  className={`absolute top-0 bottom-0 pointer-events-none border-r ${
                    beatIdx % 4 === 3 ? "border-fl-border/80" : "border-fl-border/25"
                  }`}
                />
              ))}

              {/* Notes */}
              {(activeTrack?.notes ?? [])
                .filter((n) => n.pitch >= MIN_PITCH && n.pitch <= MAX_PITCH)
                .map((note) => {
                  const top = (MAX_PITCH - note.pitch) * ROW_HEIGHT + 1;
                  const left = note.start_beat * BEAT_WIDTH + 1;
                  const width = Math.max(8, note.duration_beat * BEAT_WIDTH - 2);
                  const isSel = note.id === selectedNoteId;
                  return (
                    <div
                      key={note.id}
                      data-note-element="true"
                      onMouseDown={(e) => handleNoteDrag(e, note)}
                      style={{
                        top,
                        left,
                        width,
                        height: ROW_HEIGHT - 2,
                        backgroundColor: activeTrack?.color ?? "#00e5a8",
                      }}
                      className={`absolute rounded-[2px] border text-[8px] font-mono font-bold text-fl-chassis px-1 flex items-center justify-between cursor-grab active:cursor-grabbing ${
                        isSel ? "border-white ring-1 ring-white" : "border-black/40"
                      }`}
                      title={`${pitchLabel(note.pitch)} | vel=${note.velocity} (PPM aby usunąć)`}
                    >
                      <span className="truncate pointer-events-none">
                        {width > 24 ? pitchLabel(note.pitch) : ""}
                      </span>
                      <div
                        data-note-element="true"
                        onMouseDown={(e) => handleNoteResize(e, note)}
                        className="w-1.5 h-full cursor-ew-resize hover:bg-white/60 shrink-0"
                      />
                    </div>
                  );
                })}

              {/* Playhead */}
              <div
                style={{ left: currentBeat * BEAT_WIDTH }}
                className="absolute top-0 bottom-0 w-[2px] bg-fl-mint shadow-[0_0_8px_#00e5a8] pointer-events-none z-20"
              />
            </div>

            {/* Bottom Velocity Lane */}
            <div className="h-14 bg-fl-chassis border-t border-fl-border relative">
              <div className="absolute left-1 top-0.5 text-[8px] font-mono uppercase text-fl-muted pointer-events-none">
                Velocity
              </div>
              {(activeTrack?.notes ?? []).map((note) => {
                const heightPct = Math.max(10, Math.round((note.velocity / 127) * 100));
                return (
                  <div
                    key={`vel_${note.id}`}
                    onMouseDown={(e) => handleVelocityDrag(e, note)}
                    style={{
                      left: note.start_beat * BEAT_WIDTH + 2,
                      height: `${heightPct}%`,
                      backgroundColor: activeTrack?.color ?? "#ff7a00",
                    }}
                    className="absolute bottom-0 w-2 rounded-t-[1px] opacity-85 hover:opacity-100 cursor-ns-resize"
                    title={`Velocity: ${note.velocity}`}
                  />
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
