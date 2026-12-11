# MIDI Arranger AI — FL Studio DAW & AI Engine

Modularny projekt w Pythonie i TypeScript/React, który uczy się tworzyć wielościeżkowe aranżacje muzyczne (**perkusja, bas, akordy, melodia**) na podstawie zbioru plików MIDI (`.mid` / `.midi`), udostępnia pełnoprawny **interfejs webowy DAW stylizowany na FL Studio** (`frontend/`) wraz z serwerem **FastAPI + WebSockets** (`server.py`), obsługą wtyczek **VST3 (`pedalboard`)**, modułami **AI Stem Separator**, **Audio-to-MIDI**, **Smart Chord Assistant**, **Mastering FX Rack** oraz bezpośrednim mostkiem do **FL Studio** (`mido` + `python-rtmidi`).

---

## Architektura systemu

1. **Tokenizacja wielościeżkowa (REMI+ + BPE)**
   - Biblioteka `miditok` (v3.x) z szybkim backendem `symusic` (C++20).
   - Konfiguracja `miditok.REMI` + `TokenizerConfig`:
     - `use_programs=True`, `one_token_stream_for_programs=True` (REMI+ — wszystkie instrumenty w jednym strumieniu zdarzeń),
     - `use_chords=True`, `use_tempos=True`, `use_time_signatures=True`, `use_rests=True`,
     - pełna obsługa ścieżki perkusyjnej (program `-1`, eksportowanej na **Channel 10** w MIDI),
     - trenowany słownik **BPE** (`tokenizer.train(...)`, zapisywany do `data/processed/tokenizer.json`).
2. **Model autoregresyjny (`LlamaForCausalLM`)**
   - Architektura z `transformers`: ok. **42M parametrów** (`hidden_size=512`, `intermediate_size=1376`, `num_hidden_layers=8`, `num_attention_heads=8`, `max_position_embeddings=2048`).
   - Wspiera generowanie od zera, kontynuację utworu (`--seed_midi`) oraz inpainting zaznaczonych taktów w Piano Rollu (`/api/inpaint`).
3. **Backend DAW (`server.py` + `daw_modules.py`)**
   - **FastAPI + WebSockets** do komunikacji w czasie rzeczywistym (telemetria CPU/RAM, postęp treningu `train_loss`/`val_loss`, zdarzenia mostka MIDI).
   - **Host VST3 (`pedalboard`)**: skaner folderów VST3 (`C:\Program Files\Common Files\VST3`, `/Library/Audio/Plug-Ins/VST3`, `~/.vst3`), przypisywanie instrumentów do Channel Racka oraz do 8 efektów w slotach Miksera, z automatycznym fallbackiem do wbudowanego syntezatora.
   - **Moduły Premium DAW**:
     - **AI Stem Separator** (`demucs` z szybkim fallbackiem SciPy HPSS/pasmowym) — rozdzielanie audio na `Vocals`, `Drums`, `Bass`, `Other`.
     - **Audio-to-MIDI Converter** (`basic-pitch` / `librosa` YIN) — transkrypcja audio na edytowalne nuty MIDI oraz opcja użycia ich jako seed dla `LlamaForCausalLM`.
     - **Smart Chord & Scale Assistant** — progresje akordów (Dark Trap, Lo-Fi, Pop, Cinematic, Synthwave, Neo-Soul, Drill), podświetlanie skali w Piano Rollu i dopasowana linia basu.
     - **Mastering & FX Rack** — 4-pasmowy Parametric EQ, Compressor, Saturator, Stereo Widener, Reverb, Delay oraz Maximizer/Limiter z pomiarem **LUFS** i **Peak dB**.
4. **Frontend DAW (`frontend/` — React + TypeScript + Tailwind CSS)**
   - Ciemna ergonomia FL Studio: Górny Toolbar (Play/Pause/Stop/Rec, `PAT/SONG`, LCD, draggable `BPM`), **Channel Rack & Step Sequencer** (16 kroków, diody LED, VST3/CH), **Playlist** (klipy patternów, stemy, sekcje `Intro`/`Verse`/`Hook`/`Bridge`/`Outro`), interaktywny **Piano Roll** (rysowanie/przesuwanie nut, Velocity, Scale Highlighting, `AI Complete / Variation`), **Mixer** (Master + 16 Insertów, 8 slotów FX, widmo FFT/EQ) oraz **Browser** z drag-and-drop.

---

## Struktura projektu

```text
midi-arranger-ai/
├── config.py               # Centralna konfiguracja (ścieżki, REMI+, LlamaForCausalLM, GM)
├── 1_prepare_dataset.py    # Walidacja MIDI (< 8 taktów odrzucane), trening BPE i zapis sekwencji
├── 2_train.py              # Trening PyTorch (CUDA/MPS/CPU, bf16/fp16, grad accum, cosine LR)
├── 3_generate.py           # CLI i silnik generacji + eksport wielościeżkowy pod FL Studio
├── daw_modules.py          # Host VST3, Mastering FX, Chords Assistant, Stems, Audio-to-MIDI, FL Bridge
├── server.py               # Serwer FastAPI + WebSockets + obsługa UI i treningu
├── app.py                  # Lekki interfejs legacy w Gradio
├── frontend/               # Aplikacja webowa DAW (React + TypeScript + Tailwind CSS + Vite)
├── requirements.txt        # Zależności Python
├── data/
│   ├── raw_midi/           # Tutaj wrzuć swoje pliki .mid / .midi
│   └── processed/          # Przetworzony tokenizer.json oraz dataset.pt
├── checkpoints/            # Zapisane wagi modelu (best_model / latest_model)
└── outputs/                # Wygenerowane pliki .mid, renderowane .wav, stemy i paczki .zip
```

---

## Instalacja

Wymagany **Python 3.10+** oraz **Node.js 18+**.

```bash
git clone <adres-repozytorium>
cd midi-arranger-ai

python3 -m venv .venv
source .venv/bin/activate   # Na Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt

# Instalacja zależności frontendu DAW
cd frontend
npm install
npm run build
cd ..
```

> **Uwaga dla kart NVIDIA (CUDA):** jeśli `pip install -r requirements.txt` zainstaluje wersję CPU PyTorch, doinstaluj PyTorch z obsługą CUDA zgodnie z instrukcją na [pytorch.org](https://pytorch.org/get-started/locally/), np.:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu124
> ```

> **Opcjonalne biblioteki AI Audio:** do pełnego modelu separacji `demucs` lub sieci neuronowej `basic-pitch` możesz opcjonalnie doinstalować `pip install demucs basic-pitch`. Gdy ich brakuje, serwer automatycznie korzysta z wbudowanego silnika `librosa` + `scipy` i startuje bez błędów.

---

## Uruchomienie aplikacji DAW (Backend + Frontend)

### Tryb developerski (zalecany do edycji UI)
W pierwszym terminalu uruchom serwer FastAPI:
```bash
source .venv/bin/activate
uvicorn server:app --reload --host 0.0.0.0 --port 8000
```
W drugim terminalu uruchom interfejs React (Vite proxy kieruje `/api` i `/ws` na port `8000`):
```bash
cd frontend
npm run dev
```
Otwórz w przeglądarce: `http://localhost:5173`.

### Tryb produkcyjny (jeden serwer FastAPI)
Po zbudowaniu frontendu (`cd frontend && npm run build`) wystarczy sam backend:
```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```
Aplikacja będzie dostępna bezpośrednio pod `http://localhost:8000`.

---

## Konfiguracja wirtualnego portu MIDI dla FL Studio Bridge

Aby przesyłać nuty z **MIDI Arranger AI** bezpośrednio na żywo do wtyczek wewnątrz **FL Studio** (FLEX, Sytrus, Serum) na kanałach MIDI 1–16:

1. **Windows (loopMIDI):**
   - Zainstaluj darmowy sterownik **loopMIDI** (Tobias Erichsen) i utwórz nowy port wirtualny, np. `FL_Arranger_Port`.
   - W **FL Studio** otwórz `Options → MIDI Settings`, w sekcji **Input** zaznacz `FL_Arranger_Port` i kliknij **Enable**.
   - W naszym interfejsie kliknij **FL Bridge**, wybierz `FL_Arranger_Port` i naciśnij **Wyślij Nuty do FL**.
2. **macOS (IAC Driver):**
   - Otwórz *Audio MIDI Setup* → *Show MIDI Studio* → kliknij dwukrotnie **IAC Driver** → zaznacz **Device is online**.
   - W FL Studio włącz wejście **IAC Driver** w `Options → MIDI Settings`.
3. **Linux (ALSA Virtual MIDI):**
   - Załaduj moduł jądra `sudo modprobe snd-virmidi` (tworzy wirtualne porty widoczne przez `python-rtmidi` / `mido`).
   - Jeśli system pracuje bez sterownika ALSA (`/dev/snd/seq` niedostępne), backend automatycznie przechodzi w bezpieczny tryb symulacji i nadal umożliwia eksport paczki `.mid` + stemów `.wav`.

---

## Polecane publiczne zbiory danych MIDI

Aby wytrenować model `LlamaForCausalLM` na prawdziwych utworach, wrzuć do `data/raw_midi/` pliki `.mid`/`.midi`:

1. **Lakh MIDI Dataset (LMD-full / LMD-matched)** — ok. 176 000 wielościeżkowych plików MIDI z różnych gatunków.
2. **GigaMIDI** — duży, oczyszczony korpus wielościeżkowych plików MIDI z bogatą perkusją i metadanymi.
3. **POP909** — 909 profesjonalnie zaaranżowanych utworów pop (melodia, akordy, bridge).
4. **MetaMIDI Dataset (MMD)** — ponad 400 000 plików MIDI z metadanymi gatunku i instrumentarium.

---

## Praca przez CLI (skrypty wsadowe i legacy Gradio)

```bash
# 1. Przygotowanie zbioru i trening tokenizera REMI+ BPE
python 1_prepare_dataset.py

# 2. Trening LlamaForCausalLM (można też uruchomić z poziomu UI w zakładce Trening)
python 2_train.py --epochs 20 --batch_size 4 --grad_accum_steps 4

# 3. Generacja z linii poleceń (od zera lub z seeda)
python 3_generate.py --bars 16 --temperature 0.9 --top_p 0.92 --output outputs/nowy_beat.mid
python 3_generate.py --bars 16 --seed_midi moja_melodia.mid --output outputs/rozwiniecie.mid

# 4. Opcjonalny prosty interfejs legacy Gradio
python app.py
```

---

## Import wyeksportowanej paczki do FL Studio

1. Kliknij **Export FL** lub **FL Bridge → Eksportuj Paczkę do FL Studio** w aplikacji webowej (lub wygeneruj plik przez `3_generate.py`).
2. Pobierz `arrangement_multitrack.mid` lub całą paczkę `.zip` (zawierającą także osobne ścieżki `.mid` oraz wyrenderowane stemy `.wav` + `00_MASTER_MIX.wav`).
3. Przeciągnij plik `.mid` bezpośrednio na **Channel Rack** w FL Studio — perkusja trafi na **Channel 10**, a bas, akordy i melodia automatycznie rozbiją się na osobne kanały z przypisanymi programami General MIDI.
