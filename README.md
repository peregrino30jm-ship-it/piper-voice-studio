# 🎙️ Piper Voice Studio (Qwen3-TTS + Piper TTS)

An all-in-one Windows desktop application to **clone and train custom neural voices** in **Piper TTS (`.onnx`)** format with NVIDIA RTX GPU acceleration, built for ultra-fast local CPU inference (< 1 s per phrase).

### Key Features
- **1-click adaptive auto-setup**: Detects your NVIDIA GPU (RTX 2000 / 3000 / 4000 / 5000) and automatically installs matching CUDA/PyTorch wheels, Python 3.11, WSL 2, and all dependencies.
- **Autonomous 300-audio dataset generator**: Uses **Qwen3-TTS (`1.7B-Base` / `0.6B-Base`)** (or Fish Speech / OpenAudio S1-mini) from a single 10–30 s reference clip, with safe resume support.
- **Automatic silence trimming & normalization**: Converts clips to **22.05 kHz Mono PCM 16-bit** via FFmpeg and validates `metadata.csv`.
- **WSL 2 fine-tuning in 8 languages (on demand)**: Official Piper `medium` base checkpoints for `es`, `en-us`, `en-gb`, `pt-br`, `fr`, `de`, `it`, and `zh` — downloaded only when needed.
- **ONNX export & live acoustic test bench**: Export checkpoints to `.onnx` + `.onnx.json` and tune speed, articulation, and pauses directly in the app.
- **Multilingual UI (6 languages)**: Spanish (default), English, Portuguese, French, German, and Chinese (Simplified).

---

## 📋 Requirements

You only need:
1. **Operating System**: Windows 10 (up to date) or Windows 11 (64-bit).
2. **Graphics Card**: NVIDIA **GeForce RTX** (6–8 GB+ VRAM recommended; `batch_size` and CUDA wheels are tuned automatically).
3. **NVIDIA Drivers** installed and up to date on Windows.
4. **Free Disk Space**: At least **15 GB free** for virtual environments and model weights.

Everything else (**Python 3.11**, **CustomTkinter**, **FFmpeg**, **Piper Runtime**, **Qwen3-TTS**, **WSL 2 with Ubuntu**, **PyTorch CUDA**, and **`monotonic_align`**) is downloaded and configured automatically on first launch.
- If **WSL 2** is not enabled yet on your PC, Windows will show a UAC Administrator prompt and may require **at most 1 reboot** to enable virtualization.
- *Troubleshooting tip if Ubuntu is stuck on WSL 1*: run `wsl --update` and `wsl --set-version Ubuntu 2` in PowerShell as Administrator (on Windows 10, if a kernel update is required, install Microsoft's official package from `https://aka.ms/wsl2kernel` and run `wsl --set-version Ubuntu 2` again).

---

## 🚀 Quick Start & First-Time Setup

1. Clone or download this repository into a folder without special characters (e.g., `C:\Proyectos\Piper-Voice-Studio`).
2. Run **`iniciar_piper_studio.bat`** (or `python app.py`).
   - The launcher automatically installs Python 3.11.9 and `customtkinter` if missing.
3. **First-time automatic setup (Tab `1. Environment Diagnostics`)**:
   - The app detects your NVIDIA GPU, VRAM, and WSL 2 status.
   - When pending components are found, the **Setup Assistant** pops up. Click **Yes** (or the orange **🚀 Download & Install Everything Automatically** button).
   - You will be asked which **language base model** to download now (~750 MB, ~1–5 minutes depending on your connection). You can pick one now or click *Skip for now* to download it on demand later from the Training tab.
   - The installer automatically sets up:
     - `ffmpeg.exe` and `piper_bin/piper.exe` (Windows).
     - Isolated Python 3.11 + `qwen-tts/venv` with PyTorch CUDA.
     - Piper repository, `venv-linux` with hardware-matched PyTorch CUDA (`cu118`/`cu124`), compatibility patches, and the compiled `monotonic_align` C++ extension in WSL 2.
   - Once finished, a **victory fanfare** plays and all **13 components** turn green (`✔ OK`) with a ready summary in the right-hand terminal.

> **Tip:** You can switch the interface language at any time from the **`🌐 Language:`** dropdown in the top-right corner of the header.

---

## 🧭 Step-by-Step Workflow Manual

### Step 1: Generate the 300 Training Audios (Tab `2. Dataset & Cleaning`)

To train a natural-sounding Piper voice without robotic artifacts, you need a dataset of **300 short audio clips** (~25–30 minutes total) paired with a `metadata.csv` file.

#### 1.1. Prepare your reference clip
- Obtain a clean **10–30 second** recording of the target voice (no background music, no echo, no abrupt cuts).
- Recommended format: `.wav` mono PCM 16-bit (22.05 kHz or 44.1 kHz).
- Write down the **exact transcription** (word for word, with punctuation) of what is spoken in that clip.

#### 1.2. Open the Audio Generator (Qwen3-TTS Studio)
1. In Tab **2. Dataset & Cleaning**, click **🎙️ Create Audios with Qwen3 / Fish Speech**.
2. Fill in the left panel:
   - **Voice Generation Engine**: Keep **`Qwen3-TTS 1.7B (Máxima Calidad)`** (~4.7 GB VRAM; choose `0.6B` if you have less VRAM or want faster generation). *On first use, the model downloads automatically from HuggingFace — no token required.*
   - **Voice ID name**: Short lowercase identifier without special characters (e.g., `my_narrator`).
   - **Reference WAV Audio**: Select your clean 10–30 s `.wav` clip.
   - **Output Folder**: Auto-filled (e.g., `...\Voz my_narrator`). Change it if desired.
   - **Text spoken in the Reference Audio**: Paste the exact transcription of your reference clip.
3. **Load the 300 sentences** in the right panel:
   - Use the included **`300_frases_entrenamiento.txt`** template (Spanish) or load your own UTF-8 `.txt` file with **1 sentence per line** in your target language.
4. Click **🚀 Start Generation**.
   - The app sequentially generates all 300 `.wav` files and builds `metadata.csv`.
   - **Safe resume**: If generation stops partway through, click **Start Generation** again with *"Overwrite existing audios"* **unchecked** — already-created `.wav` files are skipped automatically.
   - When done, the fanfare plays and you can load the dataset straight into Tab 2.

---

### Step 2: Validate & Clean Silences (Tab `2. Dataset & Cleaning`)

1. Select the folder containing your 300 `.wav` files and `metadata.csv`.
2. Click **Verify Dataset** to confirm all clips are present and `metadata.csv` has no formatting errors.
3. Click **Start Audio Cleaning**:
   - Converts all `.wav` files listed in `metadata.csv` to **22.05 kHz, Mono, PCM 16-bit** and trims leading/trailing dead silences using FFmpeg.
   - Saves the cleaned clips to `limpios/` and automatically excludes any reference audio file so it never triggers an extra-file warning during preprocessing.

---

### Step 3: Preprocess & Train the Voice (Tab `3. Training`)

1. Check the top settings:
   - **Active Voice**: Select or enter your voice ID.
   - **Max Epochs**: For Spanish (`davefx`), the base checkpoint starts at epoch `9,999`; adding `+1,500` to `+4,000` epochs usually gives the best result (e.g., `11700` to `14000`).
   - **Batch Size**: Recommended `8` for 8 GB VRAM and `4` for 6 GB VRAM (can be applied automatically from Tab 1).
2. Select the **Voice Language / Base Model** matching the language of your 300 sentences (`Español`, `English US`, `English UK`, `Português BR`, `Français`, `Deutsch`, `Italiano`, or `中文`).
   - Click **⬇ Download Base Model** to download it manually beforehand (shows a notice with ~750 MB size and 1–5 min estimate), or let it download on demand when you start training.
   - Once downloaded, the button turns green (**✔ Base Model Ready**).
3. Click **1. Preprocess Dataset** and wait for phonemization to finish (`dataset.jsonl` and `config.json`).
4. Click **2. Start / Resume Training**:
   - Checkpoints are saved automatically every 50 epochs.
   - Click **Safe Stop (Ctrl+C)** at any time and resume later from the latest checkpoint.
   - A victory fanfare plays when training completes.

---

### Step 4: Export to ONNX & Test the Voice (Tab `4. Export & Test Voice`)

1. Click **Search Checkpoints** and pick a checkpoint (usually the latest epoch).
2. Click **Export to ONNX** to generate the `.onnx` model and `.onnx.json` config ready for production.
3. Type a test sentence, tweak the acoustic sliders if needed, and click **▶ Synthesize & Play**:
   - **`length scale`** (speaking speed/pacing; recommended default: `1.20`).
   - **`noise w`** (phoneme articulation; recommended default: `0.95`).
   - **`sentence silence`** (pause between sentences; recommended default: `0.35s`).

---

## ⚠️ Responsible Use

This tool is intended for creative projects, accessibility, voiceovers, and personal local applications (such as karaoke announcements or home assistants). **Only clone voices for which you have explicit permission or consent.** The author is not responsible for misuse of this software.

## 📄 License

Distributed under the **MIT License**. See [LICENSE](LICENSE) for more details.
