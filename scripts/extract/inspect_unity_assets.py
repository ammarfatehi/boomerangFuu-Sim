#!/usr/bin/env python3
"""Inspect Boomerang Fu Unity assets (TimeManager, Layer Matrix, Scenes, Prefabs) using UnityPy."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import UnityPy

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = ROOT / "raw_game_files"
DEFAULT_OUT = ROOT / "raw_extracted" / "unity_inventory.json"


def find_data_dir(raw_dir: Path) -> Path:
    if (raw_dir / "Boomerang Fu_Data").is_dir():
        return raw_dir / "Boomerang Fu_Data"
    if (raw_dir / "Managed").is_dir():
        return raw_dir
    for p in raw_dir.rglob("Boomerang Fu_Data"):
        if p.is_dir():
            return p
    raise FileNotFoundError(f"Could not find 'Boomerang Fu_Data' inside {raw_dir}")


def inspect_data_dir(data_dir: Path) -> dict:
    summary: dict = {
        "data_dir": str(data_dir),
        "asset_files": [],
        "unity_version": None,
        "time_manager": None,
        "tags_and_layers": None,
        "dynamics_manager": None,
        "type_counts": Counter(),
        "scenes": [],
        "mono_scripts": [],
    }

    target_files = []
    for name in ("globalgamemanagers", "globalgamemanagers.assets", "resources.assets"):
        p = data_dir / name
        if p.is_file():
            target_files.append(p)

    for p in sorted(data_dir.iterdir()):
        if p.is_file() and (p.name.startswith("level") or p.name.startswith("sharedassets")) and not p.suffix == ".resS":
            target_files.append(p)
            if p.name.startswith("level") and "." not in p.name:
                summary["scenes"].append(p.name)

    summary["asset_files"] = [p.name for p in target_files]

    mono_script_names: set[str] = set()
    for asset_path in target_files:
        try:
            env = UnityPy.load(str(asset_path))
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] skipping {asset_path.name}: {exc}", file=sys.stderr)
            continue

        for obj in env.objects:
            tname = obj.type.name
            summary["type_counts"][tname] += 1
            if summary["unity_version"] is None and hasattr(obj, "assets_file") and getattr(obj.assets_file, "unity_version", None):
                summary["unity_version"] = obj.assets_file.unity_version

            if tname in ("TimeManager", "TagManager", "PhysicsManager", "Physics2DSettings"):
                try:
                    tree = obj.read_typetree()
                    if tname == "TimeManager":
                        summary["time_manager"] = tree
                    elif tname == "TagManager":
                        summary["tags_and_layers"] = tree
                    elif tname == "PhysicsManager":
                        summary["dynamics_manager"] = tree
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] failed reading {tname} in {asset_path.name}: {exc}", file=sys.stderr)
            elif tname == "MonoScript":
                try:
                    data = obj.read()
                    cls = getattr(data, "m_ClassName", None) or getattr(data, "name", None)
                    ns = getattr(data, "m_Namespace", "")
                    if cls:
                        mono_script_names.add(f"{ns}.{cls}" if ns else cls)
                except Exception:  # noqa: BLE001
                    pass

    summary["type_counts"] = dict(summary["type_counts"].most_common())
    summary["mono_scripts"] = sorted(mono_script_names)
    return summary


def main() -> int:
    raw_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RAW
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUT

    data_dir = find_data_dir(raw_dir)
    print(f"Inspecting Unity assets in: {data_dir}")
    summary = inspect_data_dir(data_dir)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"Unity version: {summary['unity_version']}")
    print(f"Scenes detected: {len(summary['scenes'])} ({summary['scenes'][:10]})")
    print(f"MonoScripts found: {len(summary['mono_scripts'])}")
    if summary["time_manager"]:
        print(f"Fixed Timestep: {summary['time_manager'].get('Fixed Timestep')}")
    print(f"Full inventory written to: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
