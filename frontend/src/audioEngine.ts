import type { DawTrack } from "./types";

class DawAudioEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private audioEl: HTMLAudioElement | null = null;

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.ctx = new AudioCtx();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 0.72;
      this.masterGain.connect(this.ctx.destination);
    }
    if (this.ctx.state === "suspended") {
      void this.ctx.resume();
    }
    return this.ctx;
  }

  public midiToFreq(pitch: number): number {
    return 440 * Math.pow(2, (pitch - 69) / 12);
  }

  public auditionNote(pitch: number, isDrum = false, role = "lead"): void {
    const ctx = this.ensureContext();
    const now = ctx.currentTime;
    this.triggerSynthNote(ctx, now, pitch, 0.32, 0.85, isDrum, role, 0.8, 0);
  }

  public playBeatWindow(
    tracks: DawTrack[],
    fromBeat: number,
    toBeat: number,
    bpm: number,
    patMode: boolean
  ): number[] {
    const ctx = this.ensureContext();
    const now = ctx.currentTime;
    const secPerBeat = 60 / Math.max(40, Math.min(250, bpm));
    const anySolo = tracks.some((t) => t.solo);
    const activeLevels = new Array<number>(17).fill(0);

    for (const tr of tracks) {
      if (tr.muted) continue;
      if (anySolo && !tr.solo) continue;

      if (patMode) {
        // Trigger 16-step Channel Rack pattern steps within [fromBeat % 4, toBeat % 4)
        const basePitch = tr.is_drum ? 36 : tr.role === "bass" ? 36 : tr.role === "chords" ? 60 : 72;
        for (let step = 0; step < 16; step++) {
          if (!tr.steps[step]) continue;
          const stepBeat = step * 0.25;
          const windowStart = fromBeat % 4;
          const windowEnd = windowStart + (toBeat - fromBeat);
          if (stepBeat >= windowStart && stepBeat < windowEnd) {
            const offsetSec = (stepBeat - windowStart) * secPerBeat;
            this.triggerSynthNote(
              ctx,
              now + offsetSec,
              basePitch,
              0.22 * secPerBeat,
              0.85,
              tr.is_drum,
              tr.role,
              tr.volume,
              tr.pan
            );
            const ch = Math.max(0, Math.min(16, tr.mixer_channel || 1));
            activeLevels[ch] = Math.max(activeLevels[ch], tr.volume * 0.85);
            activeLevels[0] = Math.max(activeLevels[0], tr.volume * 0.8);
          }
        }
      } else {
        for (const note of tr.notes) {
          if (note.start_beat >= fromBeat && note.start_beat < toBeat) {
            const offsetSec = (note.start_beat - fromBeat) * secPerBeat;
            const durSec = Math.min(2.5, Math.max(0.06, note.duration_beat * secPerBeat));
            const velNorm = Math.max(0.1, Math.min(1.0, note.velocity / 127));
            this.triggerSynthNote(
              ctx,
              now + offsetSec,
              note.pitch,
              durSec,
              velNorm,
              tr.is_drum,
              tr.role,
              tr.volume,
              tr.pan
            );
            const ch = Math.max(0, Math.min(16, tr.mixer_channel || 1));
            activeLevels[ch] = Math.max(activeLevels[ch], velNorm * tr.volume);
            activeLevels[0] = Math.max(activeLevels[0], velNorm * tr.volume * 0.9);
          }
        }
      }
    }
    return activeLevels;
  }

  private triggerSynthNote(
    ctx: AudioContext,
    when: number,
    pitch: number,
    durationSec: number,
    velNorm: number,
    isDrum: boolean,
    role: string,
    trackVol: number,
    pan: number
  ): void {
    if (!this.masterGain) return;
    const gainNode = ctx.createGain();
    const panner = ctx.createStereoPanner ? ctx.createStereoPanner() : null;
    const level = Math.max(0.01, velNorm * trackVol * 0.35);

    if (panner) {
      panner.pan.setValueAtTime(Math.max(-1, Math.min(1, pan)), when);
      gainNode.connect(panner);
      panner.connect(this.masterGain);
    } else {
      gainNode.connect(this.masterGain);
    }

    if (isDrum) {
      if (pitch === 35 || pitch === 36) {
        // 808 / Kick
        const osc = ctx.createOscillator();
        osc.type = "sine";
        osc.frequency.setValueAtTime(145, when);
        osc.frequency.exponentialRampToValueAtTime(44, when + 0.11);
        gainNode.gain.setValueAtTime(level * 1.4, when);
        gainNode.gain.exponentialRampToValueAtTime(0.001, when + 0.28);
        osc.connect(gainNode);
        osc.start(when);
        osc.stop(when + 0.3);
      } else if (pitch === 38 || pitch === 39 || pitch === 40) {
        // Snare / Clap
        const osc = ctx.createOscillator();
        osc.type = "triangle";
        osc.frequency.setValueAtTime(195, when);
        osc.frequency.exponentialRampToValueAtTime(95, when + 0.08);
        gainNode.gain.setValueAtTime(level * 0.9, when);
        gainNode.gain.exponentialRampToValueAtTime(0.001, when + 0.16);
        osc.connect(gainNode);
        osc.start(when);
        osc.stop(when + 0.17);
      } else {
        // Hi-Hat / Perc (high square burst)
        const osc = ctx.createOscillator();
        osc.type = "square";
        osc.frequency.setValueAtTime(5200 + (pitch % 7) * 450, when);
        const filter = ctx.createBiquadFilter();
        filter.type = "highpass";
        filter.frequency.value = 4200;
        gainNode.gain.setValueAtTime(level * 0.35, when);
        gainNode.gain.exponentialRampToValueAtTime(0.001, when + 0.065);
        osc.connect(filter);
        filter.connect(gainNode);
        osc.start(when);
        osc.stop(when + 0.07);
      }
      return;
    }

    const osc = ctx.createOscillator();
    const filter = ctx.createBiquadFilter();
    const freq = this.midiToFreq(pitch);

    if (role === "bass") {
      osc.type = "sawtooth";
      filter.type = "lowpass";
      filter.frequency.setValueAtTime(420, when);
    } else if (role === "chords") {
      osc.type = "triangle";
      filter.type = "lowpass";
      filter.frequency.setValueAtTime(2400, when);
    } else {
      osc.type = "sawtooth";
      filter.type = "lowpass";
      filter.frequency.setValueAtTime(3600, when);
    }

    osc.frequency.setValueAtTime(freq, when);
    gainNode.gain.setValueAtTime(0.001, when);
    gainNode.gain.linearRampToValueAtTime(level, when + 0.015);
    gainNode.gain.exponentialRampToValueAtTime(0.001, when + durationSec + 0.04);

    osc.connect(filter);
    filter.connect(gainNode);
    osc.start(when);
    osc.stop(when + durationSec + 0.06);
  }

  public playWavUrl(url: string): void {
    this.stopWav();
    this.audioEl = new Audio(url);
    void this.audioEl.play();
  }

  public stopWav(): void {
    if (this.audioEl) {
      this.audioEl.pause();
      this.audioEl.currentTime = 0;
      this.audioEl = null;
    }
  }
}

export const audioEngine = new DawAudioEngine();
