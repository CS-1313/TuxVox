#!/usr/bin/env bash

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

# ──────────────────────────────────────────────────────────────────
# TuxVox — Setup Script
#
# Creates (or upgrades) a Python virtual environment with unified
# CPU-only ONNX speech recognition (Parakeet + Whisper via
# sherpa-onnx), verifies Python 3.11–3.14 wheel compatibility, and
# installs the desktop launcher.
#
# Usage:
#   cd ~/TuxVox
#   ./setup.sh
#
# After setup, run with:
#   ./run.sh
# ──────────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"

echo "🎙  TuxVox Setup"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# ── Step 0: Verify Python version (3.11 – 3.14) ──────────────────
PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
PY_MAJOR="$(python3 -c 'import sys; print(sys.version_info.major)')"
PY_MINOR="$(python3 -c 'import sys; print(sys.version_info.minor)')"

if [ "$PY_MAJOR" -lt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 11 ]; }; then
    echo "❌ Python 3.11 or newer is required (detected Python $PY_VER)."
    exit 1
fi

if [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -gt 14 ]; then
    echo "⚠️  Detected Python $PY_VER (verified CPU wheels cover Python 3.11–3.14)."
    echo "   Continuing setup, though some binary wheels may build from source."
else
    echo "🐍 Detected Python $PY_VER (verified 3.11–3.14 CPU wheel compatibility)."
fi
echo ""

# ── Step 1: System dependencies ──────────────────────────────────
echo "📦 Step 1/5: Checking system dependencies..."

MISSING_PKGS=()

if [ -f /etc/os-release ]; then
    . /etc/os-release
    OS=$ID
    OS_LIKE=${ID_LIKE:-""}
else
    OS=$(uname -s)
    OS_LIKE=""
fi

if [[ "$OS" == "ubuntu" || "$OS" == "debian" || "$OS" == "kali" || "$OS_LIKE" == *"debian"* || "$OS_LIKE" == *"ubuntu"* ]]; then
    check_pkg() {
        if ! dpkg -s "$1" &>/dev/null; then
            MISSING_PKGS+=("$1")
        fi
    }
    check_pkg "libportaudio2"
    check_pkg "libsndfile1"
    check_pkg "python3-gi"
    check_pkg "python3-evdev"
    check_pkg "gir1.2-gtk-4.0"
    check_pkg "gir1.2-adw-1"

    if [ ${#MISSING_PKGS[@]} -gt 0 ]; then
        echo "   Installing missing system packages: ${MISSING_PKGS[*]}"
        echo "   (This may ask for your password)"
        echo ""
        sudo apt-get update
        sudo apt-get install -y "${MISSING_PKGS[@]}"
        echo ""
    else
        echo "   ✅ All system packages already installed."
    fi
elif [[ "$OS" == "fedora" || "$OS_LIKE" == *"fedora"* || "$OS_LIKE" == *"rhel"* ]]; then
    check_pkg_rpm() {
        if ! rpm -q "$1" &>/dev/null; then
            MISSING_PKGS+=("$1")
        fi
    }
    check_pkg_rpm "portaudio"
    check_pkg_rpm "libsndfile"
    check_pkg_rpm "python3-gobject"
    check_pkg_rpm "python3-evdev"
    check_pkg_rpm "gtk4"
    check_pkg_rpm "libadwaita"

    if [ ${#MISSING_PKGS[@]} -gt 0 ]; then
        echo "   Installing missing system packages: ${MISSING_PKGS[*]}"
        echo "   (This may ask for your password)"
        echo ""
        sudo dnf install -y "${MISSING_PKGS[@]}"
        echo ""
    else
        echo "   ✅ All system packages already installed."
    fi
elif [[ "$OS" == "arch" || "$OS_LIKE" == *"arch"* ]]; then
    check_pkg_pacman() {
        if ! pacman -Qs "$1" &>/dev/null; then
            MISSING_PKGS+=("$1")
        fi
    }
    check_pkg_pacman "portaudio"
    check_pkg_pacman "libsndfile"
    check_pkg_pacman "python-gobject"
    check_pkg_pacman "python-evdev"
    check_pkg_pacman "gtk4"
    check_pkg_pacman "libadwaita"

    if [ ${#MISSING_PKGS[@]} -gt 0 ]; then
        echo "   Installing missing system packages: ${MISSING_PKGS[*]}"
        echo "   (This may ask for your password)"
        echo ""
        sudo pacman -S --noconfirm "${MISSING_PKGS[@]}"
        echo ""
    else
        echo "   ✅ All system packages already installed."
    fi
else
    echo "   ⚠️ Unsupported OS for automatic dependency installation."
    echo "   Please ensure you have GTK4, libadwaita, portaudio, libsndfile, and python3-evdev installed."
fi

# ── Step 2: Create virtual environment ───────────────────────────
echo ""
echo "🐍 Step 2/5: Creating Python virtual environment..."

if [ -d "$VENV_DIR" ]; then
    echo "   Virtual environment already exists at $VENV_DIR (upgrading in place)"
else
    # --system-site-packages is CRITICAL:
    # It lets the venv see the system-installed PyGObject/GTK4/libadwaita
    # (and python3-evdev) bindings cleanly across distros.
    python3 -m venv --system-site-packages "$VENV_DIR"
    echo "   ✅ Created at $VENV_DIR"
fi

# ── Step 3: Install Python dependencies ──────────────────────────
echo ""
echo "📥 Step 3/5: Installing Python dependencies (CPU-only ONNX)..."
echo "   (Lightweight sherpa-onnx install — no PyTorch or ffmpeg needed)"
echo ""

# Activate the venv for this script
source "$VENV_DIR/bin/activate"

# Upgrade pip first
pip install --upgrade pip --quiet

# Install unified ONNX STT + audio + hotkey dependencies
pip install \
    "sherpa-onnx>=1.12.0" \
    "sounddevice>=0.4.6" \
    "soundfile>=0.12.1" \
    "numpy>=1.24.0" \
    "psutil>=5.9.0" \
    "pynput>=1.7.6" \
    "evdev>=1.6.0" \
    --quiet

# Install embedded CPU-only llama.cpp wheel for opt-in Experimental Local AI Cleaning
# Uses prebuilt ABI-independent py3-none CPU wheels (Python 3.11-3.14, x86_64/aarch64)
echo "   Installing embedded llama.cpp CPU wheel (for opt-in Local AI Cleaning)..."
if pip install \
    "llama-cpp-python>=0.3.38" \
    --only-binary=llama-cpp-python \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
    --quiet; then
    echo "   ✅ Embedded llama.cpp CPU wheel installed."
else
    echo "   ⚠️  Could not install prebuilt llama-cpp-python CPU wheel; Pure-STT mode still works normally."
fi

# Install TuxVox itself in editable mode
pip install -e "$SCRIPT_DIR" --quiet

# Verify critical imports cleanly inside the venv
python3 -c "import sherpa_onnx, sounddevice, soundfile, numpy, psutil, evdev"
python3 -c "import llama_cpp; print('   ✅ Verified llama_cpp:', llama_cpp.__version__)" || true

echo ""
echo "   ✅ All Python packages installed and verified."

# ── Step 4: Create launcher script ───────────────────────────────
echo ""
echo "🚀 Step 4/5: Creating launcher script..."

cat > "$SCRIPT_DIR/run.sh" << 'LAUNCHER'
#!/usr/bin/env bash
# Launch TuxVox using its virtual environment.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/.venv/bin/activate"
exec python3 -m tuxvox.main "$@"
LAUNCHER
chmod +x "$SCRIPT_DIR/run.sh"
if [ -f "$SCRIPT_DIR/uninstall.sh" ]; then
    chmod +x "$SCRIPT_DIR/uninstall.sh"
fi

echo "   ✅ Created run.sh"

# ── Step 5: Install desktop integration ──────────────────────────
echo ""
echo "🖥️  Step 5/5: Installing desktop integration..."

DESKTOP_DIR="$HOME/.local/share/applications"
ICON_DIR="$HOME/.local/share/icons/hicolor/scalable/apps"

mkdir -p "$DESKTOP_DIR"
mkdir -p "$ICON_DIR"

cp "$SCRIPT_DIR/data/org.tuxvox.TuxVox.svg" "$ICON_DIR/"

cat > "$DESKTOP_DIR/org.tuxvox.TuxVox.desktop" << DESKTOP
[Desktop Entry]
Version=1.0
Name=TuxVox
Comment=100% Offline Linux Speech-to-Text (STT) Suite
Exec=$SCRIPT_DIR/run.sh
Icon=org.tuxvox.TuxVox
Terminal=false
Type=Application
Categories=AudioVideo;Audio;
Keywords=stt;speech-to-text;speech;text;transcription;dictation;voice-typing;whisper;parakeet;offline;
StartupNotify=true
StartupWMClass=org.tuxvox.TuxVox
DESKTOP

chmod +x "$DESKTOP_DIR/org.tuxvox.TuxVox.desktop"

if command -v update-desktop-database &> /dev/null; then
    update-desktop-database "$DESKTOP_DIR"
fi
if command -v gtk-update-icon-cache &> /dev/null; then
    gtk-update-icon-cache -f -t "$HOME/.local/share/icons/hicolor" || true
fi
touch "$DESKTOP_DIR"

echo "   ✅ Desktop entry installed."

# ── Done ─────────────────────────────────────────────────────────
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✅ Setup complete!"
echo ""
echo "To launch TuxVox:"
echo ""
echo "   cd $SCRIPT_DIR"
echo "   ./run.sh"
echo ""
echo "To cleanly uninstall TuxVox later:"
echo ""
echo "   bash $SCRIPT_DIR/uninstall.sh"
echo ""
