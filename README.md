<p align="center">
  <img src="data/tuxvox-logo.png" alt="TuxVox Logo" width="100%">
</p>

# TuxVox — Offline Linux Speech-to-Text (STT)

**A fast, private, CPU-only offline speech-to-text (STT) suite for Linux.**

TuxVox lets you dictate into a built-in notepad or directly into **any** focused Linux application (Wayland or X11). Powered by [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), it supports both **NVIDIA Parakeet** (ultra-fast CPU & true live streaming) and **OpenAI Whisper** (99+ languages), plus an **opt-in Experimental Local AI** proofreading and custom-prompt engine powered by embedded [llama.cpp](https://github.com/abetlen/llama-cpp-python) — with zero telemetry, zero cloud accounts, and zero background LLM daemons.

![License](https://img.shields.io/badge/license-AGPLv3-blue.svg)
![Platform](https://img.shields.io/badge/platform-Linux-green.svg)
![Python](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue.svg)

> **🔒 100% Private & Offline**
> Every speech model and optional local AI model runs strictly on your CPU. Your voice and text are never transmitted to any server, and recorded audio is deleted immediately after transcription. The only internet access TuxVox ever makes is when you explicitly download a Speech or AI model (or open the bug-report link). After downloading a model, TuxVox works permanently offline.

---

## ✨ Features

- **Fast CPU-Only Speech Engines** — 8 curated **NVIDIA Parakeet** and **OpenAI Whisper** ONNX models via `sherpa-onnx` (no GPU, PyTorch, or `ffmpeg` required)
- **Inline Mode (Wayland + X11)** — press a global shortcut (combo or double/triple-tap) to dictate directly into **any** active Linux window
- **Live Streaming Preview & Auto-Stop** — watch words appear as you speak, followed by a final accuracy pass and optional **Auto-Stop on Silence**
- **Opt-In Local AI Cleaning (`llama.cpp`)** — off by default for lightweight Pure-STT speed; enable anytime for **🧹 Broom** proofreading, **✨ Custom Prompts**, **Broom Clipboard**, and **Auto-Groom**
- **Voice Macros & Zero-Idle-RAM Design** — spoken **Catchwords** for custom punctuation/snippets, plus **Cold Start / Dump** by default so memory is freed right after use

---

## 📦 Installation

### Quick Install / Update (Ubuntu, Debian, Fedora, Arch Linux, Kali)

The easiest way to install or update TuxVox is using the one-step script, which clones (or updates) TuxVox, installs your distribution's system dependencies, sets up the Python virtual environment with verified Python 3.11–3.14 CPU wheels, and creates the desktop launcher:

```bash
curl -sSL https://raw.githubusercontent.com/CS-1313/TuxVox/main/install.sh | bash
```

<details>
<summary><b>Manual setup (if you prefer not to run the curl script)</b></summary>

**1. Clone the repository**
```bash
git clone https://github.com/CS-1313/TuxVox.git ~/TuxVox
cd ~/TuxVox
```

**2. Run the setup script**
```bash
./setup.sh
```

> 💡 **Why a virtual environment?** Modern Linux distributions (like Ubuntu 24.04+ and Fedora) restrict system-wide `pip` installs ([PEP 668](https://peps.python.org/pep-0668/)). `./setup.sh` creates `.venv` with `--system-site-packages` so TuxVox can access your distro's GTK4 / libadwaita (`PyGObject`) and `evdev` bindings while installing prebuilt CPU-only `sherpa-onnx` and `llama-cpp-python` wheels cleanly on Python 3.11–3.14 (no PyTorch, CUDA, or `ffmpeg` required).

**3. Launch TuxVox**
```bash
./run.sh
```

</details>

---

## 🧭 Workspace Overview (5 Tabs)

| Tab | What It's For |
|-----|---------------|
| **Test Field** | Your main dictation notepad—record speech, run **🧹 Broom** or **✨ Custom Prompts**, use **Broom Clipboard**, and expand the optional in-memory **Session Log**. |
| **Custom** | Manage your spoken **Catchwords** (voice macros) and reusable **Custom Prompts** library. |
| **Engines** | Download, switch, or delete **Speech Engines** (Parakeet & Whisper) and optional **AI Engines** (curated `.gguf` models or local imports). |
| **Settings** | Configure microphone, dictation mode, Inline Mode shortcut, memory lifecycle, and optional Local AI tuning. |
| **Setup** | Verify system readiness (mic, `/dev/uinput`, engines), view or copy privacy-redacted logs, update, or uninstall. |

---

## 🎤 Usage

1. **Launch TuxVox** — opens directly on the **Test Field** tab (first launch also offers a quick jump to the **Setup** readiness checklist).
2. **Download a Speech Engine** — open **Engines → Speech Engines** and click **Download** on your preferred Parakeet or Whisper model (or click **Recommend** for a hardware-based suggestion). Clicking **Start Recording** in **Test Field** will also auto-download the currently selected speech model if it isn't installed yet.
3. **Click `Start Recording`** — speak into your microphone. Live preview text streams into the editor as you speak, or use **Transcribe on Stop** in `Settings → Speech Settings`.
4. **Click `Stop Recording`** (or let **Auto-Stop on Silence** trigger automatically) — TuxVox runs the final accuracy pass and inserts your text.
5. **Edit, Clean, or Copy** — edit freely, click **Undo** to revert, use **Copy** to put the text on your clipboard, or (with Local AI enabled) run **🧹 Broom** or a **✨ Custom Prompt** from the dropdown.

---

## 🧠 Speech Engines Catalog (ONNX · CPU-Only)

All speech models are managed under `~/.local/share/tuxvox/models/speech-models/` and run 100% offline via `sherpa-onnx`.

### Parakeet Family (NVIDIA NeMo ONNX)

| Model | Download | Est. RAM | Speed | Quality | Languages | Notes |
|-------|----------|----------|-------|---------|-----------|-------|
| **Parakeet 110M (English)** | 103 MB | ~250 MB | Ultra Fast | ★★★★☆ | English | Compact INT8 transducer with native punctuation & capitalization |
| **Parakeet Unified 0.6B (English)** | 478 MB | ~900 MB | Fast (True Streaming) | ★★★★★ | English | 560 ms true live streaming in Test Field + high-accuracy offline pass |
| **Parakeet TDT 0.6B v3 (Multilingual INT8)** | 466 MB | ~950 MB | Fast | ★★★★★ | ~25 European languages (Auto) | Automatic language detection & native punctuation |

### Whisper Family (OpenAI Whisper ONNX)

| Model | Download | Est. RAM | Speed | Quality | Languages | Notes |
|-------|----------|----------|-------|---------|-----------|-------|
| **Whisper Tiny** | 111 MB | ~200 MB | Fastest | ★★☆☆☆ | Multilingual (99+) | Lightest multilingual option for low-RAM machines |
| **Whisper Tiny.en** | 113 MB | ~200 MB | Fastest | ★★★☆☆ | English | English-specialized Tiny footprint |
| **Whisper Base** *(Default)* | 198 MB | ~350 MB | Fast | ★★★☆☆ | Multilingual (99+) | Balanced everyday multilingual model |
| **Whisper Small** | 610 MB | ~650 MB | Balanced | ★★★★☆ | Multilingual (99+) | Strong accuracy for 8 GB+ RAM systems |
| **Whisper Large-v3-Turbo (Quantized)** | 538 MB | ~1.4 GB | Moderate | ★★★★★ | Multilingual (99+) | Quantized INT8 near-flagship accuracy (12 GB+ RAM recommended) |

> Use **Recommend** in **Engines → Speech Engines** for an automatic suggestion tailored to your system's RAM and CPU thread count. Language controls in **Settings** automatically adapt to the active model's capabilities.

---

## 🤖 Opt-In Local AI Cleaning (Experimental)

TuxVox ships in **Pure-STT mode** by default (`Enable Local AI Cleaning` is **OFF**), using zero LLM memory and hiding AI panels until you opt in.

To enable it:
1. Open **Settings → AI Settings** and turn on **Enable Local AI Cleaning (Experimental)**.
2. Open **Engines → AI Engines** and download one of the 10 curated `Q4_K_M` GGUF models — or click **Import .gguf…** to copy any local text-only `.gguf` file into managed storage (`~/.local/share/tuxvox/models/cleanup-models/`).

### Curated Local AI Models (`Q4_K_M` GGUF · Embedded `llama.cpp`)

| Group | Models (Lightest → Heaviest) | Download Range | Recommended RAM |
|-------|------------------------------|----------------|-----------------|
| **Non-Thinking Models** *(Recommended for Most Users)* | IBM Granite 4.0 Nano (350M), Qwen3.5-0.8B, Gemma 3-1B, IBM Granite 4.0 Nano (1B), Qwen3.5-2B, IBM Granite 4.0 Micro (3B) | 212 – 2,002 MB | 4 – 16 GB+ Rec. |
| **Thinking / Reasoning Models** *(Experimental / Advanced)* | LFM2.5-1.2B-Thinking, DeepSeek-R1-Distill-Qwen-1.5B, LFM2.5-2.6B, Qwen3.5-4B | 697 – 2,614 MB | 8 – 16 GB+ Rec. |

### What Local AI Unlocks

- **🧹 Broom Proofreading:** Fix typos, grammar, and stray punctuation sentence by sentence (reviewing each proposed edit before applying) or across the whole note in one pass.
- **✨ Custom Prompts:** Save reusable rewrite prompts in **Custom → Custom Prompts** (starts with **Emojify**) and run them right from **Test Field**—with clean output free of chatty AI filler, and **`⏹ Stop AI`** to cancel anytime.
- **Broom Clipboard & Auto-Groom:** Paste and proofread clipboard text in one click with **Broom Clipboard**, or enable hands-free **Auto-Groom** to clean up finished dictations automatically in both **Test Field** and **Inline Mode**.
- **Smart Guardrails & Session Log:** Built-in RAM, repetition, and drift safeguards automatically adapt to your system and protect your original text—never overwriting it on an error—while an optional in-memory **Session Log** lets you inspect every dictation and AI run.

---

## ⌨️ Inline Mode — Global Hotkey & Direct Typing

Inline Mode lets you dictate into **any** application from anywhere on your desktop: press a global hotkey, speak, press it again (or let Auto-Stop on Silence trigger), and the transcribed text is typed directly into your active window. Works on both **Wayland** (including GNOME on Wayland) and **X11**.

### How It Works

- **Global hotkey** reads keyboard input devices directly (`/dev/input/event*` via `evdev`), working reliably on Wayland where normal windows cannot observe global keystrokes.
- **Inline typing** injects keystrokes at the kernel level (`/dev/uinput`), bypassing the display server so text lands in whichever window has focus without touching your clipboard.
- **Audio chimes** provide focus-safe feedback (no popup steals focus from your target app):
  - **Start** (rising tone) — recording started
  - **Stop** (falling tone) — recording stopped, transcribing
  - **Complete** — text typed into your app
  - **Error** — something went wrong (falls back safely to the TuxVox `Test Field`)

### One-Time Setup

Inline typing needs write access to `/dev/uinput`. Run the helper script **once**:

```bash
sudo bash ~/TuxVox/scripts/setup-uinput.sh
```

This loads the `uinput` kernel module (now and on boot), adds your user to the `input` group, and installs `/etc/udev/rules.d/99-tuxvox-uinput.rules`.

> **Important:** If the script adds you to the `input` group for the first time, **reboot your computer** for group membership to take effect, then verify green status in the **Setup** tab.

> **Note for X11 users:** On X11 sessions, TuxVox can also fall back to `xdotool` (`sudo apt install xdotool`), though `/dev/uinput` is preferred because it works seamlessly on Wayland too.

### Using Inline Mode

1. Open **Settings → Speech Settings** and enable **Inline Mode** (customize **Record Shortcut** with any combo like `Ctrl+Shift+L`, or double-tap / triple-tap a single key such as `Right Ctrl (×2)` or `Left Shift (×3)`).
2. Click into any application where you want to type.
3. Press your hotkey — hear the **start** chime and speak.
4. Press your hotkey again — hear the **stop** chime, then the **complete** chime once text is typed (with optional **Auto-Groom** cleanup if enabled).

---

## 📁 Data & Storage Locations

TuxVox follows the XDG Base Directory Specification:

| Purpose | Path |
|---------|------|
| Settings & Profiles | `~/.config/tuxvox/settings.json` |
| Downloaded Speech Models (ONNX) | `~/.local/share/tuxvox/models/speech-models/` |
| Downloaded / Imported AI Models (GGUF) | `~/.local/share/tuxvox/models/cleanup-models/` |
| Optional Daily Transcription History | `~/Documents/TuxVox/` *(when enabled in Settings)* |
| Desktop Launcher & Icon | `~/.local/share/applications/org.tuxvox.TuxVox.desktop`, `~/.local/share/icons/hicolor/scalable/apps/org.tuxvox.TuxVox.svg` |

---

## 🔧 Troubleshooting

| Symptom | Fix |
|---------|-----|
| General bugs or unexpected behavior | 1. Fully quit TuxVox (`Quit Fully` if Inline Mode background mode is active).<br>2. Open the **Setup** tab to check Microphone, `/dev/uinput`, Speech Engine, and Local AI readiness.<br>3. Re-run `./setup.sh` (or the `curl` update command) to refresh dependencies. |
| Full wipe and fresh reinstall | ⚠️ **Warning:** Deletes settings, downloaded models, and any history saved inside `~/TuxVox`.<br><br>`bash ~/TuxVox/uninstall.sh --yes --remove-app-dir && curl -sSL https://raw.githubusercontent.com/CS-1313/TuxVox/main/install.sh \| bash` |
| Inline hotkey does nothing | Confirm you are in the `input` group (`groups \| grep input`) and reboot after running `setup-uinput.sh`. |
| Nothing is typed in Inline Mode | `/dev/uinput` isn't writable yet — run `sudo bash ~/TuxVox/scripts/setup-uinput.sh`, reboot, and verify `Inline Typing Ready` in **Setup**. |
| Text goes to the wrong window | Ensure your target window has focus before pressing the hotkey; TuxVox intentionally suppresses overlays during Inline Mode so focus stays put. |
| Some characters are missing in Inline Mode | Kernel `uinput` typing uses a US keyboard layout; characters outside that layout are skipped. |
| Local AI runtime missing | Re-run `./setup.sh` so the prebuilt CPU `llama-cpp-python` wheel is installed into `.venv`. Pure-STT mode continues working even without it. |
| AI output truncated inside `<think>` block | Increase **Context Window** (`3072` or `4096`) in **Settings → AI Settings**, or disable **Thinking Mode** / switch to a fast non-thinking model. |

---

## 🗑 Uninstalling

TuxVox includes a clean uninstaller that removes `.venv`, `run.sh`, `~/.config/tuxvox`, `~/.local/share/tuxvox` (all downloaded Speech & AI models), the desktop entry/icon, and optionally the `/dev/uinput` udev rule and application folder:

```bash
bash ~/TuxVox/uninstall.sh
```

Non-interactive full removal (including the cloned folder):

```bash
bash ~/TuxVox/uninstall.sh --yes --remove-app-dir
```

<details>
<summary><b>Manual removal (optional)</b></summary>

```bash
rm -rf ~/TuxVox ~/.config/tuxvox ~/.local/share/tuxvox
rm -f ~/.local/share/applications/org.tuxvox.TuxVox.desktop
rm -f ~/.local/share/icons/hicolor/scalable/apps/org.tuxvox.TuxVox.svg
```

If you previously ran `setup-uinput.sh` and want to remove the udev rule:

```bash
sudo rm -f /etc/udev/rules.d/99-tuxvox-uinput.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

*(Optionally remove yourself from the `input` group with `sudo gpasswd -d $USER input` and reboot.)*

</details>

---

## 🐛 Bug Reports

Found a bug? Open the **Setup** tab to inspect logs in **View Diagnostic Log** or click **Copy Redacted Log** (replaces transcribed speech with `[REDACTED]`), then [open an issue on GitHub](https://github.com/CS-1313/TuxVox/issues/new?template=bug_report.md).

## 📄 License

GNU Affero General Public License v3.0 — see [LICENSE](LICENSE) for details.
