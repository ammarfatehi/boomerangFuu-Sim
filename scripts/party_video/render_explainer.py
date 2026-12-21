#!/usr/bin/env python3
"""Narrate + render one explainer scene into an MP4 with its voiceover.

    <manim-venv python> render_explainer.py explainers/example_rl_d73.py out_dir

Reads the scene's BEATS, makes Kore narration (narrate.py), renders the Manim scene paced to it at
1080p30, and muxes -> out_dir/explainer.mp4.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "explainers"))
from narrate import narrate  # noqa: E402


def main(scene_file: str, out_dir: str) -> Path:
    scene = Path(scene_file).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location(scene.stem, scene)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    durs = narrate(list(mod.Explainer.BEATS), out / "vo")
    limit = float(os.environ.get("EXPLAINER_MAX_S", "30"))
    if sum(durs) > limit:
        sys.exit(f"narration is {sum(durs):.1f}s, over the {limit:.0f}s cap; shorten BEATS. Per beat: "
                 + ", ".join(f"{d:.1f}s" for d in durs))
    env = {**os.environ, "BEATS_JSON": str(out / "vo" / "beats.json"),
           "PYTHONPATH": os.pathsep.join([str(HERE / "explainers"), os.environ.get("PYTHONPATH", "")])}
    media = out / "media"
    broll = bool(getattr(mod.Explainer, "BROLL", False))  # transparent render, composited over blurred gameplay
    ext = "mov" if broll else "mp4"
    r = subprocess.run([sys.executable, "-m", "manim", "-qh", "--fps", "30", "--media_dir", str(media), "-o", f"scene.{ext}",
                        "--disable_caching", *(["-t"] if broll else []), str(scene), "Explainer"], env=env,
                       capture_output=True, text=True, check=False)
    if r.returncode:
        sys.exit(r.stdout[-3000:] + r.stderr[-3000:])
    vid = next(media.rglob(f"scene.{ext}"))
    for old in out.glob("explainer.*"):
        old.unlink()
    final = out / f"explainer.{ext}"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(vid), "-i", str(out / "vo" / "narration.wav"),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(final)], check=True)
    shutil.copy(vid, out / f"explainer_silent.{ext}")
    print(json.dumps({"video": str(final), "seconds": sum(json.loads((out / 'vo' / 'beats.json').read_text())["durations"])}))
    return final


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
