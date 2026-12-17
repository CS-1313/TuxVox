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
# TuxVox — Clean Uninstaller
#
# Removes TuxVox's virtual environment, configuration, managed
# speech/AI models, desktop launcher/icon, and optionally removes
# the application directory and /dev/uinput udev rule.
#
# Usage:
#   bash uninstall.sh [--yes] [--remove-app-dir]
# ──────────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/tuxvox"
DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/tuxvox"
DESKTOP_FILE="$HOME/.local/share/applications/org.tuxvox.TuxVox.desktop"
ICON_FILE="$HOME/.local/share/icons/hicolor/scalable/apps/org.tuxvox.TuxVox.svg"
UINPUT_RULE="/etc/udev/rules.d/99-tuxvox-uinput.rules"

AUTO_YES=false
REMOVE_APP_DIR=false

for arg in "$@"; do
    case "$arg" in
        -y|--yes)
            AUTO_YES=true
            ;;
        --remove-app-dir)
            REMOVE_APP_DIR=true
            ;;
        -h|--help)
            echo "Usage: bash uninstall.sh [--yes] [--remove-app-dir]"
            exit 0
            ;;
    esac
done

echo "🗑️  TuxVox Clean Uninstaller"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "The following TuxVox files and directories will be removed:"
echo "  • Virtual environment: $SCRIPT_DIR/.venv"
echo "  • Config & settings:   $CONFIG_DIR"
echo "  • Managed models:      $DATA_DIR"
echo "  • Desktop launcher:    $DESKTOP_FILE"
echo "  • App icon:            $ICON_FILE"
if [ "$REMOVE_APP_DIR" = true ]; then
    echo "  • App directory:       $SCRIPT_DIR"
fi
echo ""

if [ "$AUTO_YES" = false ]; then
    read -r -p "Proceed with uninstalling TuxVox? [y/N] " REPLY
    if [[ ! "$REPLY" =~ ^[Yy]$ ]]; then
        echo "Uninstall cancelled."
        exit 0
    fi
fi

# 1. Remove virtual environment & generated launcher
if [ -d "$SCRIPT_DIR/.venv" ]; then
    echo "Removing virtual environment ($SCRIPT_DIR/.venv)..."
    rm -rf "$SCRIPT_DIR/.venv"
fi
if [ -f "$SCRIPT_DIR/run.sh" ]; then
    rm -f "$SCRIPT_DIR/run.sh"
fi

# 2. Remove XDG config directory
if [ -d "$CONFIG_DIR" ]; then
    echo "Removing configuration directory ($CONFIG_DIR)..."
    rm -rf "$CONFIG_DIR"
fi

# 3. Remove XDG data directory (all downloaded speech & AI models)
if [ -d "$DATA_DIR" ]; then
    echo "Removing managed models & data ($DATA_DIR)..."
    rm -rf "$DATA_DIR"
fi

# 4. Remove desktop entry and icon
if [ -f "$DESKTOP_FILE" ]; then
    echo "Removing desktop entry ($DESKTOP_FILE)..."
    rm -f "$DESKTOP_FILE"
fi
if [ -f "$ICON_FILE" ]; then
    echo "Removing icon ($ICON_FILE)..."
    rm -f "$ICON_FILE"
fi

if command -v update-desktop-database &> /dev/null && [ -d "$HOME/.local/share/applications" ]; then
    update-desktop-database "$HOME/.local/share/applications" || true
fi
if command -v gtk-update-icon-cache &> /dev/null && [ -d "$HOME/.local/share/icons/hicolor" ]; then
    gtk-update-icon-cache -f -t "$HOME/.local/share/icons/hicolor" || true
fi

# 5. Optional /dev/uinput rule cleanup guidance
if [ -f "$UINPUT_RULE" ]; then
    echo ""
    echo "ℹ️  Optional system cleanup detected: $UINPUT_RULE"
    if [ "$AUTO_YES" = false ]; then
        read -r -p "Remove the TuxVox /dev/uinput udev rule now (requires sudo)? [y/N] " UREPLY
        if [[ "$UREPLY" =~ ^[Yy]$ ]]; then
            sudo rm -f "$UINPUT_RULE"
            sudo udevadm control --reload-rules || true
            sudo udevadm trigger || true
            echo "   ✅ Removed $UINPUT_RULE"
        else
            echo "   Kept $UINPUT_RULE. To remove later, run:"
            echo "     sudo rm -f $UINPUT_RULE && sudo udevadm control --reload-rules"
        fi
    else
        echo "   Skipped root-owned $UINPUT_RULE in non-interactive mode. To remove manually:"
        echo "     sudo rm -f $UINPUT_RULE && sudo udevadm control --reload-rules"
    fi
fi

# 6. Optional application directory removal
if [ "$REMOVE_APP_DIR" = false ] && [ "$AUTO_YES" = false ]; then
    echo ""
    read -r -p "Also delete the TuxVox application folder ($SCRIPT_DIR)? [y/N] " DREPLY
    if [[ "$DREPLY" =~ ^[Yy]$ ]]; then
        REMOVE_APP_DIR=true
    fi
fi

if [ "$REMOVE_APP_DIR" = true ]; then
    echo "Removing application directory ($SCRIPT_DIR)..."
    cd "$HOME"
    rm -rf "$SCRIPT_DIR"
fi

echo ""
echo "✅ TuxVox has been cleanly uninstalled."
