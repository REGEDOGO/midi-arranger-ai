import React, { useState } from "react";
import { Activity, Sliders, Volume2 } from "lucide-react";
import type { MasteringFXConfig, MasteringMetrics, MixerChannel, VST3Plugin } from "../types";

interface MixerViewProps {
  channels: MixerChannel[];
  channelLevels: number[];
  metrics: MasteringMetrics;
  plugins: VST3Plugin[];
  isBusy: boolean;
  onUpdateFx: (channelIndex: number, params: Partial<MasteringFXConfig> & { volume?: number; pan?: number; muted?: boolean; solo?: boolean }) => void;
  onAssignSlot: (channelIndex: number, slotIndex: number, pluginId: string | null, enabled: boolean) => void;
  onRenderMaster: () => void;
}

export const MixerView: React.FC<MixerViewProps> = ({
  channels,
  channelLevels,
  metrics,
  plugins,
  isBusy,
  onUpdateFx,
  onAssignSlot,
  onRenderMaster,
}) => {
  const [selectedChIdx, setSelectedChIdx] = useState(0);

  const selectedChannel = channels.find((c) => c.index === selectedChIdx) ?? channels[0];
  const fxPlugins = plugins.filter((p) => p.category === "effect");

  const handleSlotDrop = (e: React.DragEvent, chIdx: number, slotIdx: number) => {
    e.preventDefault();
    const raw = e.dataTransfer.getData("application/x-fl-browser");
    if (!raw) return;
    try {
      const parsed = JSON.parse(raw);
      if (parsed.type === "plugin" && parsed.plugin?.id) {
        onAssignSlot(chIdx, slotIdx, parsed.plugin.id, true);
      }
    } catch {
      // ignore
    }
  };

  // Build SVG path for EQ curve
  const eqPoints = (metrics.eq_curve || []).map((pt, idx, arr) => {
    const x = (idx / Math.max(1, arr.length - 1)) * 280;
    const y = 40 - Math.max(-12, Math.min(12, pt.db)) * 2.5;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  return (
    <section className="bg-fl-panel border border-fl-border rounded-[2px] flex flex-col overflow-hidden h-full">
      {/* Header */}
      <div className="h-7 px-2.5 bg-fl-surface border-b border-fl-border flex items-center justify-between shrink-0">
        <div className="flex items-center gap-2">
          <Sliders className="w-3.5 h-3.5 text-fl-orange" />
          <span className="text-[11px] font-bold uppercase tracking-wider text-fl-text">
            Mixer & Mastering FX Rack (Pedalboard DSP + VST3)
          </span>
        </div>
        <div className="flex items-center gap-3 font-mono text-[10px]">
          <span className="text-fl-mint">LUFS: {metrics.lufs.toFixed(1)}</span>
          <span className="text-fl-amber">Peak: {metrics.peak_db.toFixed(1)} dB</span>
          <button
            onClick={onRenderMaster}
            disabled={isBusy}
            className="px-2 py-0.5 bg-fl-mint/20 hover:bg-fl-mint/30 border border-fl-mint/50 text-fl-mint font-sans font-semibold rounded-[2px] flex items-center gap-1"
          >
            <Volume2 className="w-3 h-3" />
            <span>Renderuj & Zmierz LUFS</span>
          </button>
        </div>
      </div>

      {/* Main Layout: Left 17 Mixer Strips + Right 8 FX Slots & Mastering Rack */}
      <div className="flex-1 flex overflow-hidden">
        {/* Channel Strips */}
        <div className="flex-1 overflow-x-auto p-1.5 flex gap-1 bg-[#161a20]">
          {channels.map((ch) => {
            const isMaster = ch.index === 0;
            const isSelected = ch.index === selectedChIdx;
            const level = Math.max(0.05, Math.min(1, channelLevels[ch.index] ?? (isMaster ? 0.45 : 0.25)));
            return (
              <div
                key={ch.index}
                onClick={() => setSelectedChIdx(ch.index)}
                className={`w-16 shrink-0 rounded-[2px] border p-1.5 flex flex-col items-center justify-between cursor-pointer transition ${
                  isSelected
                    ? "bg-fl-raised border-fl-orange"
                    : isMaster
                    ? "bg-fl-surface border-fl-mint/40"
                    : "bg-fl-panel border-fl-border hover:border-fl-borderLight"
                }`}
              >
                <div className="w-full text-center">
                  <div
                    className={`text-[9px] font-bold truncate ${
                      isMaster ? "text-fl-mint" : "text-fl-text"
                    }`}
                  >
                    {ch.name}
                  </div>
                  <div className="text-[8px] font-mono text-fl-muted">
                    {isMaster ? "M" : `INS ${ch.index}`}
                  </div>
                </div>

                {/* Mute / Solo */}
                <div className="flex items-center gap-1 my-1">
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      onUpdateFx(ch.index, { muted: !ch.muted });
                    }}
                    className={`w-3 h-3 rounded-full border ${
                      !ch.muted ? "bg-fl-mint border-emerald-300" : "bg-fl-chassis border-fl-border"
                    }`}
                    title="Mute"
                  />
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      onUpdateFx(ch.index, { solo: !ch.solo });
                    }}
                    className={`px-1 text-[8px] font-bold rounded-[1px] border ${
                      ch.solo
                        ? "bg-fl-amber text-fl-chassis border-amber-300"
                        : "bg-fl-chassis text-fl-muted border-fl-border"
                    }`}
                  >
                    S
                  </button>
                </div>

                {/* Pan */}
                <input
                  type="range"
                  min={-1}
                  max={1}
                  step={0.05}
                  value={ch.pan}
                  onClick={(e) => e.stopPropagation()}
                  onChange={(e) => onUpdateFx(ch.index, { pan: parseFloat(e.target.value) })}
                  className="fl-slider w-12"
                  title="Pan"
                />

                {/* Peak Meter + Vertical Fader */}
                <div className="flex items-end gap-1.5 h-28 my-1">
                  {/* Meter */}
                  <div className="w-2.5 h-full bg-fl-chassis border border-fl-border rounded-[1px] overflow-hidden flex flex-col justify-end p-[1px]">
                    <div
                      style={{ height: `${Math.round(level * 100)}%` }}
                      className="w-full bg-gradient-to-t from-fl-mint via-fl-amber to-fl-crimson transition-all duration-100"
                    />
                  </div>
                  {/* Fader */}
                  <div className="h-full flex items-center justify-center w-5">
                    <input
                      type="range"
                      min={0}
                      max={1.25}
                      step={0.02}
                      value={ch.volume}
                      onClick={(e) => e.stopPropagation()}
                      onChange={(e) =>
                        onUpdateFx(ch.index, { volume: parseFloat(e.target.value) })
                      }
                      style={{
                        transform: "rotate(-90deg)",
                        width: "102px",
                      }}
                      className="fl-slider"
                      title={`Volume: ${Math.round(ch.volume * 100)}%`}
                    />
                  </div>
                </div>

                <div className="text-[9px] font-mono text-fl-muted tabular-nums">
                  {Math.round(ch.volume * 100)}%
                </div>
              </div>
            );
          })}
        </div>

        {/* Right Side: 8 FX Slots + 7-Module Mastering Rack + Spectrum/EQ */}
        {selectedChannel && (
          <aside className="w-80 bg-fl-panel border-l border-fl-border p-2 overflow-y-auto shrink-0 space-y-2">
            {/* EQ + Spectrum Visualizer */}
            <div className="bg-fl-chassis border border-fl-border rounded-[2px] p-1.5">
              <div className="flex items-center justify-between text-[9px] font-bold uppercase text-fl-muted mb-1">
                <span className="flex items-center gap-1 text-fl-text">
                  <Activity className="w-3 h-3 text-fl-orange" />
                  Widmo FFT & Krzywa EQ ({selectedChannel.name})
                </span>
                <span className="font-mono text-fl-mint">
                  {metrics.lufs.toFixed(1)} LUFS
                </span>
              </div>
              <svg viewBox="0 0 280 80" className="w-full h-20 bg-[#0e1116] border border-fl-border/60 rounded-[1px]">
                {/* Center 0dB line */}
                <line x1="0" y1="40" x2="280" y2="40" stroke="#2d3440" strokeDasharray="3 3" />
                {/* Spectrum bars */}
                {(metrics.spectrum || []).map((val, idx) => {
                  const barW = 280 / 32;
                  const barH = Math.max(2, val * 74);
                  return (
                    <rect
                      key={idx}
                      x={idx * barW + 1}
                      y={80 - barH}
                      width={Math.max(2, barW - 2)}
                      height={barH}
                      fill="#00e5a8"
                      fillOpacity={0.35}
                    />
                  );
                })}
                {/* EQ Curve */}
                {eqPoints.length > 1 && (
                  <polyline
                    fill="none"
                    stroke="#ff7a00"
                    strokeWidth="2"
                    points={eqPoints.join(" ")}
                  />
                )}
              </svg>
            </div>

            {/* 8 FX Slots */}
            <div className="bg-fl-surface border border-fl-border rounded-[2px] p-1.5 space-y-1">
              <div className="text-[10px] font-bold uppercase tracking-wider text-fl-text">
                8 Slotów FX ({selectedChannel.name})
              </div>
              {selectedChannel.slots.map((slot) => (
                <div
                  key={slot.slot}
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={(e) => handleSlotDrop(e, selectedChannel.index, slot.slot)}
                  className="flex items-center gap-1.5 bg-fl-chassis border border-fl-border px-1.5 py-0.5 rounded-[1px]"
                >
                  <span className="text-[9px] font-mono text-fl-muted w-4">
                    S{slot.slot + 1}
                  </span>
                  <select
                    value={slot.plugin_id ?? ""}
                    onChange={(e) =>
                      onAssignSlot(
                        selectedChannel.index,
                        slot.slot,
                        e.target.value || null,
                        Boolean(e.target.value)
                      )
                    }
                    className="flex-1 bg-transparent text-[10px] text-fl-text outline-none"
                  >
                    <option value="">-- Pusty slot --</option>
                    {fxPlugins.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                  <button
                    onClick={() =>
                      onAssignSlot(
                        selectedChannel.index,
                        slot.slot,
                        slot.plugin_id,
                        !slot.enabled
                      )
                    }
                    className={`w-2.5 h-2.5 rounded-full ${
                      slot.enabled && slot.plugin_id ? "bg-fl-mint" : "bg-fl-border"
                    }`}
                    title="Włącz/Wyłącz slot"
                  />
                </div>
              ))}
            </div>

            {/* 7-Module Mastering & FX Rack Parameters */}
            <div className="bg-fl-surface border border-fl-border rounded-[2px] p-2 space-y-2 text-[10px]">
              <div className="flex items-center justify-between">
                <span className="font-bold uppercase tracking-wider text-fl-orange">
                  Mastering & FX Rack
                </span>
                <label className="flex items-center gap-1 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={selectedChannel.fx.enabled}
                    onChange={(e) =>
                      onUpdateFx(selectedChannel.index, { enabled: e.target.checked })
                    }
                    className="accent-fl-mint"
                  />
                  <span>Aktywny</span>
                </label>
              </div>

              {/* 4-Band EQ */}
              <div className="grid grid-cols-2 gap-1.5 bg-fl-chassis p-1.5 border border-fl-border rounded-[1px]">
                {[
                  { key: "eq_low_db" as const, label: "EQ Low 100Hz" },
                  { key: "eq_lowmid_db" as const, label: "EQ LoMid 400Hz" },
                  { key: "eq_highmid_db" as const, label: "EQ HiMid 2.5k" },
                  { key: "eq_high_db" as const, label: "EQ High 8kHz" },
                ].map((item) => (
                  <label key={item.key} className="space-y-0.5">
                    <div className="flex justify-between text-[9px] text-fl-muted">
                      <span>{item.label}</span>
                      <span className="font-mono text-fl-text">
                        {selectedChannel.fx[item.key].toFixed(1)}dB
                      </span>
                    </div>
                    <input
                      type="range"
                      min={-12}
                      max={12}
                      step={0.5}
                      value={selectedChannel.fx[item.key]}
                      onChange={(e) =>
                        onUpdateFx(selectedChannel.index, {
                          [item.key]: parseFloat(e.target.value),
                        })
                      }
                      className="fl-slider w-full"
                    />
                  </label>
                ))}
              </div>

              {/* Dynamics, Saturation, Stereo, Reverb, Delay, Limiter */}
              <div className="space-y-1.5 bg-fl-chassis p-1.5 border border-fl-border rounded-[1px]">
                {[
                  { key: "comp_threshold_db" as const, label: "Compressor Thresh", min: -40, max: 0, step: 1, unit: "dB" },
                  { key: "comp_ratio" as const, label: "Compressor Ratio", min: 1, max: 12, step: 0.5, unit: ":1" },
                  { key: "sat_drive_db" as const, label: "Saturator Drive", min: 0, max: 20, step: 0.5, unit: "dB" },
                  { key: "stereo_width" as const, label: "Stereo Widener", min: 0.2, max: 2.0, step: 0.05, unit: "x" },
                  { key: "reverb_wet" as const, label: "Studio Reverb Mix", min: 0, max: 0.8, step: 0.02, unit: "" },
                  { key: "delay_mix" as const, label: "Stereo Delay Mix", min: 0, max: 0.8, step: 0.02, unit: "" },
                  { key: "limiter_threshold_db" as const, label: "Maximizer Ceiling", min: -12, max: -0.1, step: 0.1, unit: "dB" },
                  { key: "limiter_gain_db" as const, label: "Maximizer Gain", min: 0, max: 12, step: 0.5, unit: "dB" },
                ].map((ctrl) => (
                  <label key={ctrl.key} className="block space-y-0.5">
                    <div className="flex justify-between text-[9px] text-fl-muted">
                      <span>{ctrl.label}</span>
                      <span className="font-mono text-fl-mint">
                        {selectedChannel.fx[ctrl.key].toFixed(2)}
                        {ctrl.unit}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={ctrl.min}
                      max={ctrl.max}
                      step={ctrl.step}
                      value={selectedChannel.fx[ctrl.key]}
                      onChange={(e) =>
                        onUpdateFx(selectedChannel.index, {
                          [ctrl.key]: parseFloat(e.target.value),
                        })
                      }
                      className="fl-slider w-full"
                    />
                  </label>
                ))}
              </div>
            </div>
          </aside>
        )}
      </div>
    </section>
  );
};
