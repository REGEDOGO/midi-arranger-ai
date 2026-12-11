"""Gradio web interface for midi-arranger-ai."""

from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path
from typing import Any

import gradio as gr

import config


def _load_generate_module():
    """Dynamically import 3_generate.py without triggering CLI main()."""
    module_path = Path(__file__).resolve().parent / "3_generate.py"
    spec = importlib.util.spec_from_file_location("midi_arranger_generate", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_gen_mod = _load_generate_module()


def _format_summary_markdown(info: dict[str, Any]) -> str:
    """Format generated track metadata into a clean Markdown table."""
    mode_label = "Kontynuacja z pliku seed" if info["mode"] == "continuation" else "Generowanie od zera"
    lines = [
        f"### Wygenerowano aranżację ({mode_label})",
        f"- **Plik wyjściowy:** `{info['output_path']}`",
        f"- **Checkpoint:** `{info['checkpoint']}`",
        f"- **Urządzenie:** `{info['device']}`",
        f"- **Wygenerowane tokeny:** `{info['generated_tokens']}` | **Łączna liczba nut:** `{info['total_notes']}`",
        "",
        "| Kanał / Rola | Program GM | Perkusja (Ch 10) | Liczba nut |",
        "|---|---:|:---:|---:|",
    ]
    for track in info["tracks"]:
        drum_badge = "Tak" if track["is_drum"] else "Nie"
        prog_str = "Drums (-1)" if track["program"] == -1 else str(track["program"])
        lines.append(
            f"| {track['name']} | {prog_str} | {drum_badge} | {track['notes']} |"
        )

    if info.get("fallback_enriched_roles"):
        lines.extend(
            [
                "",
                "> **Uwaga:** Model z krótkiego treningu testowego nie wygenerował wszystkich ról samodzielnie — "
                f"uzupełniono brakujące warstwy: `{', '.join(info['fallback_enriched_roles'])}`.",
            ]
        )
    return "\n".join(lines)


def run_generation(
    seed_file: str | None,
    bars: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed_value: float | None,
    checkpoint_dir: str,
) -> tuple[str | None, str]:
    """Handle Gradio generation button click."""
    config.ensure_directories()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = config.OUTPUTS_DIR / f"arrangement_{timestamp}.mid"

    parsed_seed: int | None = None
    if seed_value is not None:
        parsed_seed = int(seed_value)

    try:
        out_file, info = _gen_mod.generate_arrangement(
            bars=int(bars),
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            seed_midi=seed_file if seed_file else None,
            output_path=output_path,
            checkpoint_dir=Path(checkpoint_dir.strip() or config.BEST_MODEL_DIR),
            seed=parsed_seed,
        )
    except FileNotFoundError as exc:
        raise gr.Error(
            f"Brak wytrenowanego checkpointu lub pliku tokenizera: {exc}. "
            "Najpierw uruchom 1_prepare_dataset.py i 2_train.py."
        ) from exc
    except Exception as exc:
        raise gr.Error(f"Błąd podczas generowania aranżacji: {exc}") from exc

    return str(out_file), _format_summary_markdown(info)


def create_app() -> gr.Blocks:
    """Build the Gradio Blocks application."""
    with gr.Blocks(title="MIDI Arranger AI — Multitrack FL Studio Generator") as demo:
        gr.Markdown(
            """
            # MIDI Arranger AI
            Generator wielościeżkowych aranżacji MIDI (**Perkusja (Ch 10), Bas, Akordy, Melodia**)
            oparty o **REMI+ BPE (`miditok` + `symusic`)** oraz model **`LlamaForCausalLM`**.
            Gotowy plik `.mid` możesz bezpośrednio przeciągnąć do **Channel Racka w FL Studio**.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                seed_file_input = gr.File(
                    label="Opcjonalny Seed MIDI (tryb kontynuacji utworu)",
                    file_types=[".mid", ".midi"],
                    type="filepath",
                )
                bars_slider = gr.Slider(
                    minimum=4,
                    maximum=64,
                    step=1,
                    value=config.DEFAULT_BARS,
                    label="Liczba taktów (--bars)",
                )
                temperature_slider = gr.Slider(
                    minimum=0.1,
                    maximum=2.0,
                    step=0.05,
                    value=config.DEFAULT_TEMPERATURE,
                    label="Temperatura (--temperature)",
                )
                top_p_slider = gr.Slider(
                    minimum=0.1,
                    maximum=1.0,
                    step=0.02,
                    value=config.DEFAULT_TOP_P,
                    label="Nucleus Sampling (--top_p)",
                )
                top_k_slider = gr.Slider(
                    minimum=1,
                    maximum=200,
                    step=1,
                    value=config.DEFAULT_TOP_K,
                    label="Top-K (--top_k)",
                )
                seed_number = gr.Number(
                    label="Ziarno losowości (opcjonalne, puste = losowe)",
                    value=None,
                    precision=0,
                )
                checkpoint_box = gr.Textbox(
                    label="Ścieżka checkpointu modelu",
                    value=str(config.BEST_MODEL_DIR),
                )
                generate_btn = gr.Button("Generuj aranżację MIDI", variant="primary")

            with gr.Column(scale=1):
                output_file = gr.File(
                    label="Wygenerowany plik .mid (gotowy do FL Studio)",
                    interactive=False,
                )
                summary_md = gr.Markdown(
                    value="Kliknij **Generuj aranżację MIDI**, aby utworzyć wielościeżkowy plik `.mid`."
                )

        generate_btn.click(
            fn=run_generation,
            inputs=[
                seed_file_input,
                bars_slider,
                temperature_slider,
                top_p_slider,
                top_k_slider,
                seed_number,
                checkpoint_box,
            ],
            outputs=[output_file, summary_md],
        )

    return demo


demo = create_app()

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
