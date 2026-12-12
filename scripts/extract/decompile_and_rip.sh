#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RAW_DIR="${1:-$ROOT_DIR/raw_game_files}"
OUT_DIR="${2:-$ROOT_DIR/raw_extracted}"

export DOTNET_ROOT="$HOME/.dotnet"
export DOTNET_ROLL_FORWARD=Major
export PATH="$HOME/.dotnet:$HOME/.dotnet/tools:$HOME/.cargo/bin:$PATH"

echo "=== Boomerang Fu Phase 1 Inspection & Decompilation ==="
echo "Raw directory: $RAW_DIR"
echo "Output directory: $OUT_DIR"

# Locate Boomerang Fu_Data directory (either directly in raw_game_files or nested one level)
DATA_DIR=""
if [[ -d "$RAW_DIR/Boomerang Fu_Data" ]]; then
  DATA_DIR="$RAW_DIR/Boomerang Fu_Data"
elif [[ -d "$RAW_DIR/Managed" ]]; then
  DATA_DIR="$RAW_DIR"
else
  DATA_DIR="$(find "$RAW_DIR" -maxdepth 3 -type d -name "Boomerang Fu_Data" | head -n 1 || true)"
fi

if [[ -z "$DATA_DIR" || ! -d "$DATA_DIR" ]]; then
  echo "ERROR: Could not find 'Boomerang Fu_Data' inside $RAW_DIR" >&2
  exit 1
fi

echo "Found Unity data dir: $DATA_DIR"

# Detect Mono vs IL2CPP
if [[ -f "$DATA_DIR/Managed/Assembly-CSharp.dll" ]]; then
  echo "Scripting backend: MONO (Assembly-CSharp.dll detected)"
elif [[ -d "$DATA_DIR/il2cpp_data" ]]; then
  echo "Scripting backend: IL2CPP (il2cpp_data detected) — requires Il2CppDumper" >&2
  exit 2
else
  echo "ERROR: Neither Managed/Assembly-CSharp.dll nor il2cpp_data found in $DATA_DIR" >&2
  exit 1
fi

mkdir -p "$OUT_DIR/cs" "$OUT_DIR/unity"

# Decompile Assembly-CSharp.dll (and firstpass if present)
echo "Decompiling Assembly-CSharp.dll -> $OUT_DIR/cs/Assembly-CSharp ..."
rm -rf "$OUT_DIR/cs/Assembly-CSharp"
ilspycmd -p -r "$DATA_DIR/Managed" -o "$OUT_DIR/cs/Assembly-CSharp" "$DATA_DIR/Managed/Assembly-CSharp.dll"

if [[ -f "$DATA_DIR/Managed/Assembly-CSharp-firstpass.dll" ]]; then
  echo "Decompiling Assembly-CSharp-firstpass.dll -> $OUT_DIR/cs/Assembly-CSharp-firstpass ..."
  rm -rf "$OUT_DIR/cs/Assembly-CSharp-firstpass"
  ilspycmd -p -r "$DATA_DIR/Managed" -o "$OUT_DIR/cs/Assembly-CSharp-firstpass" "$DATA_DIR/Managed/Assembly-CSharp-firstpass.dll"
fi

CS_COUNT="$(find "$OUT_DIR/cs" -name '*.cs' | wc -l | tr -d ' ')"
echo "Decompiled $CS_COUNT C# source files."

echo "Listing key Unity asset files:"
ls -lh "$DATA_DIR" | head -n 30

echo "=== Done! Next step: inspect C# + assets via scripts/extract/inspect_unity_assets.py ==="
