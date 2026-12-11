import React, { useState } from "react";
import {
  Activity,
  Cable,
  Cpu,
  Download,
  Play,
  Sparkles,
  Square,
  X,
} from "lucide-react";
import type { TrainStatus } from "../types";

interface AiArrangeModalProps {
  isOpen: boolean;
  activeTab: "arrange" | "train" | "bridge";
  bpm: number;
  selectedKey: string;
  selectedScale: string;
  selectedMood: string;
  checkpoints: { name: string; path: string }[];
  midiPorts: string[];
  recommendedPort: string;
  trainStatus: TrainStatus;
  isBusy: boolean;
  lastExportLinks: {
    midiUrl?: string | null;
    wavUrl?: string | null;
    zipUrl?: string | null;
    infoText?: string;
  };
  onClose: () => void;
  onChangeTab: (tab: "arrange" | "train" | "bridge") => void;
  onGenerate: (params: {
    mode: "from_scratch" | "continuation";
    bars: number;
    temperature: number;
    top_p: number;
    top_k: number;
    key: string;
    scale: string;
    mood: string;
    checkpoint: string;
  }) => void;
  onStartTraining: (params: {
    prepare_dataset: boolean;
    epochs: number;
    batch_size: number;
    grad_accum_steps: number;
    lr: number;
    max_steps: number;
  }) => void;
  onStopTraining: () => void;
  onSendToFlPort: (portName: string) => void;
  onExportFlPackage: (targetDir: string, renderStems: boolean) => void;
}

export const AiArrangeModal: React.FC<AiArrangeModalProps> = ({
  isOpen,
  activeTab,
  bpm,
  selectedKey,
  selectedScale,
  selectedMood,
  checkpoints,
  midiPorts,
  recommendedPort,
  trainStatus,
  isBusy,
  lastExportLinks,
  onClose,
  onChangeTab,
  onGenerate,
  onStartTraining,
  onStopTraining,
  onSendToFlPort,
  onExportFlPackage,
}) => {
  const [genMode, setGenMode] = useState<"from_scratch" | "continuation">("from_scratch");
  const [bars, setBars] = useState(8);
  const [temperature, setTemperature] = useState(0.9);
  const [topP, setTopP] = useState(0.92);
  const [topK, setTopK] = useState(50);
  const [key, setKey] = useState(selectedKey);
  const [scale, setScale] = useState(selectedScale);
  const [mood, setMood] = useState(selectedMood);
  const [checkpoint, setCheckpoint] = useState(
    checkpoints[0]?.path ?? "checkpoints/best_model"
  );

  // Training params
  const [prepareDataset, setPrepareDataset] = useState(false);
  const [epochs, setEpochs] = useState(10);
  const [batchSize, setBatchSize] = useState(4);
  const [gradAccum, setGradAccum] = useState(4);
  const [lr, setLr] = useState(0.0003);
  const [maxSteps, setMaxSteps] = useState(0);

  // FL Bridge params
  const [portName, setPortName] = useState(recommendedPort);
  const [exportDir, setExportDir] = useState("");
  const [renderStems, setRenderStems] = useState(true);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4">
      <div className="w-full max-w-2xl bg-fl-panel border border-fl-borderLight rounded-[2px] shadow-2xl overflow-hidden flex flex-col max-h-[90vh]">
        {/* Modal Header */}
        <div className="h-10 px-3 bg-fl-surface border-b border-fl-border flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-fl-orange" />
            <span className="text-xs font-bold uppercase tracking-wider text-fl-text">
              AI Studio & FL Studio Bridge
            </span>
          </div>
          <button onClick={onClose} className="text-fl-muted hover:text-white p-1">
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Tabs */}
        <div className="grid grid-cols-3 bg-fl-chassis border-b border-fl-border p-1 gap-1 text-[11px] font-semibold">
          <button
            onClick={() => onChangeTab("arrange")}
            className={`py-1.5 rounded-[2px] flex items-center justify-center gap-1.5 ${
              activeTab === "arrange"
                ? "bg-fl-orange text-fl-chassis font-bold"
                : "text-fl-muted hover:text-fl-text"
            }`}
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>AI Arrange (Generacja)</span>
          </button>
          <button
            onClick={() => onChangeTab("train")}
            className={`py-1.5 rounded-[2px] flex items-center justify-center gap-1.5 ${
              activeTab === "train"
                ? "bg-fl-mint text-fl-chassis font-bold"
                : "text-fl-muted hover:text-fl-text"
            }`}
          >
            <Cpu className="w-3.5 h-3.5" />
            <span>Trening Modelu AI</span>
          </button>
          <button
            onClick={() => onChangeTab("bridge")}
            className={`py-1.5 rounded-[2px] flex items-center justify-center gap-1.5 ${
              activeTab === "bridge"
                ? "bg-fl-amber text-fl-chassis font-bold"
                : "text-fl-muted hover:text-fl-text"
            }`}
          >
            <Cable className="w-3.5 h-3.5" />
            <span>FL Studio Bridge</span>
          </button>
        </div>

        {/* Body */}
        <div className="p-4 overflow-y-auto space-y-4 text-xs">
          {activeTab === "arrange" && (
            <>
              <div className="grid grid-cols-2 gap-3">
                <label className="space-y-1">
                  <span className="text-[10px] font-bold uppercase text-fl-muted">Tryb generacji</span>
                  <select
                    value={genMode}
                    onChange={(e) => setGenMode(e.target.value as "from_scratch" | "continuation")}
                    className="w-full bg-fl-chassis border border-fl-border rounded-[2px] px-2 py-1.5 text-fl-text"
                  >
                    <option value="from_scratch">Od zera (Nowy wielościeżkowy układ)</option>
                    <option value="continuation">Kontynuacja z aktualnego stanu Piano Roll</option>
                  </select>
                </label>

                <label className="space-y-1">
                  <span className="text-[10px] font-bold uppercase text-fl-muted">Checkpoint modelu</span>
                  <select
                    value={checkpoint}
                    onChange={(e) => setCheckpoint(e.target.value)}
                    className="w-full bg-fl-chassis border border-fl-border rounded-[2px] px-2 py-1.5 text-fl-mint font-mono"
                  >
                    {checkpoints.length === 0 ? (
                      <option value="checkpoints/best_model">
                        checkpoints/best_model (Smart Fallback)
                      </option>
                    ) : (
                      checkpoints.map((cp) => (
                        <option key={cp.path} value={cp.path}>
                          {cp.name}
                        </option>
                      ))
                    )}
                  </select>
                </label>
              </div>

              <div className="grid grid-cols-3 gap-3">
                <label className="space-y-1">
                  <span className="text-[10px] font-bold uppercase text-fl-muted">Tonacja (Key)</span>
                  <select
                    value={key}
                    onChange={(e) => setKey(e.target.value)}
                    className="w-full bg-fl-chassis border border-fl-border rounded-[2px] px-2 py-1.5"
                  >
                    {["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"].map((k) => (
                      <option key={k} value={k}>
                        {k}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="space-y-1">
                  <span className="text-[10px] font-bold uppercase text-fl-muted">Skala</span>
                  <select
                    value={scale}
                    onChange={(e) => setScale(e.target.value)}
                    className="w-full bg-fl-chassis border border-fl-border rounded-[2px] px-2 py-1.5"
                  >
                    {["Minor", "Major", "Dorian", "Phrygian", "Harmonic Minor", "Pentatonic Minor"].map(
                      (s) => (
                        <option key={s} value={s}>
                          {s}
                        </option>
                      )
                    )}
                  </select>
                </label>
                <label className="space-y-1">
                  <span className="text-[10px] font-bold uppercase text-fl-muted">Klimat / Gatunek</span>
                  <select
                    value={mood}
                    onChange={(e) => setMood(e.target.value)}
                    className="w-full bg-fl-chassis border border-fl-border rounded-[2px] px-2 py-1.5 text-fl-amber"
                  >
                    {["Dark Trap", "Lo-Fi", "Pop", "Cinematic", "Synthwave", "Neo-Soul", "Drill"].map(
                      (m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      )
                    )}
                  </select>
                </label>
              </div>

              <div className="grid grid-cols-2 gap-3 bg-fl-surface p-3 border border-fl-border rounded-[2px]">
                <label className="space-y-1">
                  <div className="flex justify-between text-[10px] text-fl-muted">
                    <span>Liczba taktów (--bars)</span>
                    <span className="font-mono text-fl-orange">{bars}</span>
                  </div>
                  <input
                    type="range"
                    min={4}
                    max={32}
                    step={1}
                    value={bars}
                    onChange={(e) => setBars(parseInt(e.target.value, 10))}
                    className="fl-slider w-full"
                  />
                </label>
                <label className="space-y-1">
                  <div className="flex justify-between text-[10px] text-fl-muted">
                    <span>Temperature</span>
                    <span className="font-mono text-fl-mint">{temperature.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={1.8}
                    step={0.05}
                    value={temperature}
                    onChange={(e) => setTemperature(parseFloat(e.target.value))}
                    className="fl-slider w-full"
                  />
                </label>
                <label className="space-y-1">
                  <div className="flex justify-between text-[10px] text-fl-muted">
                    <span>Top-P</span>
                    <span className="font-mono text-fl-text">{topP.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.2}
                    max={1.0}
                    step={0.02}
                    value={topP}
                    onChange={(e) => setTopP(parseFloat(e.target.value))}
                    className="fl-slider w-full"
                  />
                </label>
                <label className="space-y-1">
                  <div className="flex justify-between text-[10px] text-fl-muted">
                    <span>Top-K</span>
                    <span className="font-mono text-fl-text">{topK}</span>
                  </div>
                  <input
                    type="range"
                    min={5}
                    max={150}
                    step={5}
                    value={topK}
                    onChange={(e) => setTopK(parseInt(e.target.value, 10))}
                    className="fl-slider w-full"
                  />
                </label>
              </div>

              <button
                onClick={() =>
                  onGenerate({
                    mode: genMode,
                    bars,
                    temperature,
                    top_p: topP,
                    top_k: topK,
                    key,
                    scale,
                    mood,
                    checkpoint,
                  })
                }
                disabled={isBusy}
                className="w-full py-2.5 bg-fl-orange hover:bg-amber-500 text-fl-chassis font-bold rounded-[2px] flex items-center justify-center gap-2 transition disabled:opacity-50"
              >
                <Sparkles className="w-4 h-4" />
                <span>
                  {isBusy
                    ? "Generowanie aranżacji..."
                    : `Generuj ${bars} taktów @ ${bpm} BPM (Drums + Bass + Chords + Lead)`}
                </span>
              </button>
            </>
          )}

          {activeTab === "train" && (
            <>
              <div className="grid grid-cols-3 gap-2 bg-fl-surface p-2.5 border border-fl-border rounded-[2px]">
                <label className="space-y-1">
                  <span className="text-[10px] text-fl-muted">Epochs</span>
                  <input
                    type="number"
                    min={1}
                    max={200}
                    value={epochs}
                    onChange={(e) => setEpochs(parseInt(e.target.value || "5", 10))}
                    className="w-full bg-fl-chassis border border-fl-border px-2 py-1 rounded-[2px] font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[10px] text-fl-muted">Batch Size</span>
                  <input
                    type="number"
                    min={1}
                    max={64}
                    value={batchSize}
                    onChange={(e) => setBatchSize(parseInt(e.target.value || "4", 10))}
                    className="w-full bg-fl-chassis border border-fl-border px-2 py-1 rounded-[2px] font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[10px] text-fl-muted">Grad Accum</span>
                  <input
                    type="number"
                    min={1}
                    max={32}
                    value={gradAccum}
                    onChange={(e) => setGradAccum(parseInt(e.target.value || "4", 10))}
                    className="w-full bg-fl-chassis border border-fl-border px-2 py-1 rounded-[2px] font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[10px] text-fl-muted">Learning Rate</span>
                  <input
                    type="number"
                    step={0.0001}
                    value={lr}
                    onChange={(e) => setLr(parseFloat(e.target.value || "0.0003"))}
                    className="w-full bg-fl-chassis border border-fl-border px-2 py-1 rounded-[2px] font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[10px] text-fl-muted">Max Steps (0=all)</span>
                  <input
                    type="number"
                    min={0}
                    value={maxSteps}
                    onChange={(e) => setMaxSteps(parseInt(e.target.value || "0", 10))}
                    className="w-full bg-fl-chassis border border-fl-border px-2 py-1 rounded-[2px] font-mono"
                  />
                </label>
                <label className="flex items-center gap-1.5 pt-4 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={prepareDataset}
                    onChange={(e) => setPrepareDataset(e.target.checked)}
                    className="accent-fl-mint"
                  />
                  <span className="text-[10px]">Przelicz BPE z raw_midi/</span>
                </label>
              </div>

              <div className="flex items-center gap-2">
                <button
                  onClick={() =>
                    onStartTraining({
                      prepare_dataset: prepareDataset,
                      epochs,
                      batch_size: batchSize,
                      grad_accum_steps: gradAccum,
                      lr,
                      max_steps: maxSteps,
                    })
                  }
                  disabled={trainStatus.running}
                  className="flex-1 py-2 bg-fl-mint hover:bg-emerald-400 text-fl-chassis font-bold rounded-[2px] flex items-center justify-center gap-1.5 disabled:opacity-50"
                >
                  <Play className="w-3.5 h-3.5" />
                  <span>{trainStatus.running ? `Trening (${trainStatus.stage})...` : "Uruchom Trening LlamaForCausalLM"}</span>
                </button>
                <button
                  onClick={onStopTraining}
                  disabled={!trainStatus.running}
                  className="px-4 py-2 bg-fl-crimson/20 hover:bg-fl-crimson/30 border border-fl-crimson text-fl-crimson font-bold rounded-[2px] flex items-center gap-1 disabled:opacity-40"
                >
                  <Square className="w-3.5 h-3.5" />
                  <span>Stop</span>
                </button>
              </div>

              {/* Train / Val Loss History */}
              <div className="bg-fl-chassis border border-fl-border rounded-[2px] p-2 space-y-1.5">
                <div className="flex items-center justify-between text-[10px] font-bold uppercase text-fl-text">
                  <span className="flex items-center gap-1">
                    <Activity className="w-3.5 h-3.5 text-fl-mint" />
                    Status: <span className="text-fl-orange">{trainStatus.stage}</span>
                  </span>
                  <span className="font-mono text-fl-muted">
                    Epoch {trainStatus.current_epoch}/{trainStatus.total_epochs}
                  </span>
                </div>
                {trainStatus.last_error && (
                  <div className="p-1.5 bg-fl-crimson/20 border border-fl-crimson text-fl-crimson text-[10px] font-mono">
                    {trainStatus.last_error}
                  </div>
                )}
                {trainStatus.history.length > 0 && (
                  <div className="grid grid-cols-4 gap-1 text-[10px] font-mono bg-fl-panel p-1.5 rounded-[1px]">
                    {trainStatus.history.slice(-4).map((h) => (
                      <div key={h.epoch} className="border-r border-fl-border last:border-r-0 px-1">
                        <div className="text-fl-muted">Ep {h.epoch}</div>
                        <div className="text-fl-orange">tr: {h.train_loss.toFixed(3)}</div>
                        <div className="text-fl-mint">val: {h.val_loss.toFixed(3)}</div>
                      </div>
                    ))}
                  </div>
                )}
                <div className="h-32 overflow-y-auto bg-[#0e1116] border border-fl-border p-1.5 font-mono text-[10px] text-fl-muted space-y-0.5">
                  {trainStatus.logs.length === 0 ? (
                    <div>Brak logów treningowych. Wrzuć pliki .mid do data/raw_midi/ i kliknij Uruchom.</div>
                  ) : (
                    trainStatus.logs.map((line, i) => <div key={i}>{line}</div>)
                  )}
                </div>
              </div>
            </>
          )}

          {activeTab === "bridge" && (
            <>
              <div className="bg-fl-surface border border-fl-border rounded-[2px] p-3 space-y-2.5">
                <div className="text-[11px] font-bold text-fl-amber uppercase">
                  1. Strumieniowanie MIDI w czasie rzeczywistym (Kanały 1–16)
                </div>
                <p className="text-[10px] text-fl-muted">
                  Wybierz wirtualny port MIDI (np. <b>loopMIDI</b> na Windows lub <b>IAC Driver</b> na macOS), aby sterować wtyczkami FLEX, Sytrus lub Serum bezpośrednio w FL Studio.
                </p>
                <div className="flex gap-2">
                  <select
                    value={portName}
                    onChange={(e) => setPortName(e.target.value)}
                    className="flex-1 bg-fl-chassis border border-fl-border rounded-[2px] px-2 py-1.5 text-fl-text font-mono text-[11px]"
                  >
                    {midiPorts.map((p) => (
                      <option key={p} value={p}>
                        {p}
                      </option>
                    ))}
                  </select>
                  <button
                    onClick={() => onSendToFlPort(portName)}
                    disabled={isBusy}
                    className="px-3 py-1.5 bg-fl-amber hover:bg-amber-400 text-fl-chassis font-bold rounded-[2px] text-[11px]"
                  >
                    Wyślij Nuty do FL
                  </button>
                </div>
              </div>

              <div className="bg-fl-surface border border-fl-border rounded-[2px] p-3 space-y-2.5">
                <div className="text-[11px] font-bold text-fl-mint uppercase">
                  2. Eksport Projektu (.mid wielościeżkowy + Stemy .wav + .zip)
                </div>
                <input
                  type="text"
                  value={exportDir}
                  onChange={(e) => setExportDir(e.target.value)}
                  placeholder="Opcjonalny folder docelowy FL Studio (puste = outputs/)"
                  className="w-full bg-fl-chassis border border-fl-border rounded-[2px] px-2 py-1.5 text-[11px] font-mono text-fl-text"
                />
                <label className="flex items-center gap-2 text-[11px] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={renderStems}
                    onChange={(e) => setRenderStems(e.target.checked)}
                    className="accent-fl-mint"
                  />
                  <span>Wyrenderuj osobne stemy .wav (z efektami Pedalboard) + 00_MASTER_MIX.wav</span>
                </label>
                <button
                  onClick={() => onExportFlPackage(exportDir, renderStems)}
                  disabled={isBusy}
                  className="w-full py-2 bg-fl-mint hover:bg-emerald-400 text-fl-chassis font-bold rounded-[2px] flex items-center justify-center gap-2"
                >
                  <Download className="w-4 h-4" />
                  <span>Eksportuj Paczkę do FL Studio</span>
                </button>
              </div>

              {(lastExportLinks.midiUrl || lastExportLinks.zipUrl || lastExportLinks.wavUrl) && (
                <div className="bg-fl-chassis border border-fl-mint/50 p-2.5 rounded-[2px] space-y-1.5">
                  <div className="text-[10px] font-bold text-fl-mint uppercase">
                    Gotowe pliki do pobrania:
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {lastExportLinks.midiUrl && (
                      <a
                        href={lastExportLinks.midiUrl}
                        download
                        className="px-2.5 py-1 bg-fl-orange text-fl-chassis font-bold rounded-[2px] text-[10px]"
                      >
                        Pobierz .MID
                      </a>
                    )}
                    {lastExportLinks.wavUrl && (
                      <a
                        href={lastExportLinks.wavUrl}
                        download
                        className="px-2.5 py-1 bg-fl-mint text-fl-chassis font-bold rounded-[2px] text-[10px]"
                      >
                        Pobierz Master .WAV
                      </a>
                    )}
                    {lastExportLinks.zipUrl && (
                      <a
                        href={lastExportLinks.zipUrl}
                        download
                        className="px-2.5 py-1 bg-fl-amber text-fl-chassis font-bold rounded-[2px] text-[10px]"
                      >
                        Pobierz Paczkę .ZIP (MIDI + Stemy)
                      </a>
                    )}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
