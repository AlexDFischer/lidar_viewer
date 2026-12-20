#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="$(readlink -f -- "$0")"
SOURCE_DIR="$(cd -- "$(dirname -- "$SCRIPT_PATH")" && pwd)"
INSTALL_DIR="${YALE_INSTALL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/yale}"
BIN_DIR="${YALE_BIN_DIR:-$HOME/.local/bin}"

ensure_pixi() {
    if command -v pixi >/dev/null 2>&1; then
        return 0
    fi
    if [ -x "$HOME/.pixi/bin/pixi" ]; then
        export PATH="$HOME/.pixi/bin:$PATH"
        return 0
    fi

    echo "pixi not found; installing pixi..."
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL https://pixi.sh/install.sh | sh
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- https://pixi.sh/install.sh | sh
    else
        echo "Error: pixi is required to install YALE, and neither curl nor wget is available." >&2
        echo "Install pixi from https://pixi.prefix.dev/latest/installation/ and re-run this script." >&2
        exit 1
    fi

    if [ -x "$HOME/.pixi/bin/pixi" ]; then
        export PATH="$HOME/.pixi/bin:$PATH"
    fi
    if ! command -v pixi >/dev/null 2>&1; then
        echo "Error: pixi installation finished, but 'pixi' was not found on PATH." >&2
        exit 1
    fi
}

ensure_pixi

mkdir -p "$INSTALL_DIR"
INSTALL_REAL="$(cd -- "$INSTALL_DIR" && pwd)"

if [ "$SOURCE_DIR" != "$INSTALL_REAL" ]; then
    echo "Installing YALE files to $INSTALL_DIR..."
    for dir in bin src .cache examples; do
        if [ ! -d "$SOURCE_DIR/$dir" ]; then
            if [ "$dir" = "examples" ]; then
                continue
            fi
            echo "Error: expected directory '$dir' in $SOURCE_DIR." >&2
            exit 1
        fi
        rm -rf "$INSTALL_DIR/$dir"
        cp -R "$SOURCE_DIR/$dir" "$INSTALL_DIR/$dir"
    done
    chmod 755 "$INSTALL_DIR/bin/yale"

    for file in pixi.toml pixi.lock pyproject.toml README.md example_settings.yaml install.sh; do
        if [ -f "$SOURCE_DIR/$file" ]; then
            cp "$SOURCE_DIR/$file" "$INSTALL_DIR/$file"
        fi
    done
    if [ -f "$INSTALL_DIR/install.sh" ]; then
        chmod 755 "$INSTALL_DIR/install.sh"
    fi

    if [ ! -e "$INSTALL_DIR/settings.yaml" ] && [ -f "$SOURCE_DIR/settings.yaml" ]; then
        cp "$SOURCE_DIR/settings.yaml" "$INSTALL_DIR/settings.yaml"
    fi
fi

echo "Setting up Pixi environment in $INSTALL_DIR..."
(cd "$INSTALL_DIR" && pixi install --locked)

mkdir -p "$BIN_DIR"
ln -sf "$INSTALL_DIR/bin/yale" "$BIN_DIR/yale"

echo "Installed YALE to $INSTALL_DIR"
echo "Linked $BIN_DIR/yale -> $INSTALL_DIR/bin/yale"
case ":${PATH:-}:" in
    *":$BIN_DIR:"*) ;;
    *)
        echo "Note: $BIN_DIR is not currently on your PATH. Add it to run 'yale' directly."
        ;;
esac
