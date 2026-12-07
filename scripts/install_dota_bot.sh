#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SRC_LUA="$REPO_ROOT/lua/bot_invoker.lua"
DEFAULT_BOTS_DIR="$HOME/.local/share/Steam/steamapps/common/dota 2 beta/game/dota/scripts/vscripts/bots"
TARGET_BOTS_DIR="${1:-$DEFAULT_BOTS_DIR}"

if [ ! -f "$SRC_LUA" ]; then
    echo "Error: Missing source Lua bridge: $SRC_LUA" >&2
    exit 1
fi

if [ ! -d "$TARGET_BOTS_DIR" ]; then
    echo "Error: Dota 2 bots directory does not exist: $TARGET_BOTS_DIR" >&2
    exit 1
fi

cp "$SRC_LUA" "$TARGET_BOTS_DIR/bot_invoker.lua"
echo "Installed: $TARGET_BOTS_DIR/bot_invoker.lua"
