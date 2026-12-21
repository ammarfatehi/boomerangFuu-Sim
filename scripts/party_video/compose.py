#!/usr/bin/env python3
"""Build the narrated recap video from a recap folder (party_recap.py + party_recap_deck.py output).

    <manim-venv python> compose.py replays/recap/<date> [--server http://127.0.0.1:8790] [--jobs 3]
    -> replays/recap/<date>/video/recap.mp4

Inputs in the recap folder:
  stats.json, roasts.json, slides.json, index.html   (from the stats + deck steps)
  video_script.json   narration per slide; written with defaults on the first run, edit and re-run
  explainers/<bot slug>.py   optional Manim scene (class Explainer(BeatScene)) shown after that bot's intro slide
  art/<anything>.png  optional; award slides use art/award_<n>.png when present (Gemini-made)

Every step is cached (stills, clips, narration, explainers), so a re-run after editing the script only
redoes what changed. The party server must be running (clips are rendered by its 3D viewer).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from narrate import narrate  # noqa: E402

HZ = 60
FPS = 30
SPEED = 1.5  # replay playback speed in the video
PAD_IN, PAD_OUT = 0.15, 0.4  # silence before / after each slide's narration
MIN_SLIDE = 3.0
# Slides shown over blurred, darkened gameplay (the rest stay on the plain background).
BROLL_KINDS = {"title", "standings", "who", "style", "champion"}
BLUR = "scale=960:540,gblur=sigma=14,scale=1920:1080,eq=saturation=0.55,colorchannelmixer=rr=0.30:gg=0.30:bb=0.36"


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def sh(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode:
        sys.exit(f"command failed: {' '.join(cmd[:6])} ...\n{r.stderr[-2000:]}")


# ---------------------------------------------------------------------------- narration script
def default_script(slides: list[dict], S: dict, R: dict) -> list[dict]:
    B, rb = S["bots"], R.get("bots", {})
    order = sorted(B, key=lambda n: -S["rating"][n])
    out = []
    for i, m in enumerate(slides):
        k, n = m["kind"], m.get("bot")
        r = rb.get(n, {}) if n else {}
        roasts = [x for x in r.get("roasts", []) if x]
        if k == "title":
            lines = [R.get("title", "The Bot League."), R.get("subtitle", "")]
        elif k == "standings":
            lines = [f"So. {len(B)} bots, {sum(b['rounds'] for b in B.values()) // 2} rounds, and I watched every one of them.",
                     f"{B[order[0]]['owner'].capitalize()} came first. {B[order[-1]]['owner'].capitalize()} came last. "
                     "I'll start at the bottom, because I'm not cruel. Okay, I'm a little cruel."]
        elif k == "who":
            lines = [r.get("contrast", ""), r.get("approach", ""), roasts[0] if roasts else ""]
        elif k == "clip":
            idx = 1 if m["clip"] == "highlight" else 2
            lines = [r.get(m["clip"], ""), roasts[idx] if len(roasts) > idx else ""]
        elif k == "grid":
            lines = ["Here's who beats whom. Blue means the row wins. Orange means the row should rethink some life choices."]
        elif k == "latency":
            fast = min(B, key=lambda x: B[x]["latency_ms"]["p99"])
            slow = max(B, key=lambda x: B[x]["latency_ms"]["p99"])
            lines = [f"Thinking time, per tick. The limit is five milliseconds. {fast} barely thinks. {slow} overthinks. Relatable."]
        elif k == "scatter":
            lines = ["Does a bigger brain help? Parameters along the bottom, rating up the side. I'll let you draw your own conclusions. They're bad."]
        elif k == "style":
            lines = ["And the play-style receipts. Kills, throws, dashes, slashes, and how long everyone just stood there."]
        elif k == "award":
            lines = [f"And the award for {m['award']} goes to... {n}.", m.get("line", "")]
        elif k == "champion":
            lines = [f"Your champion: {B[n]['owner'].capitalize()}, with {n}.", R.get("closing", "")]
        else:
            lines = []
        out.append({"slide": i, "kind": k, "bot": n, "lines": [x for x in lines if x]})
    return out


# ---------------------------------------------------------------------------- clip windows
def key_tick(replay: dict, seat: int, kind: str) -> int:
    """Highlight: the seat's last kill. Blooper: the seat's death. Fallback: the end."""
    best = None
    for f in replay["frames"]:
        for ev in f.get("events", []) or []:
            if ev.get("type") != "kill":
                continue
            if kind == "highlight" and ev.get("killer_id") == seat and ev.get("victim_id") != seat:
                best = f["tick"]
            if kind == "blooper" and ev.get("victim_id") == seat:
                best = f["tick"]
    return best if best is not None else replay["frames"][-1]["tick"]


IDS = ("id", "owner_id", "owner", "thrower_id", "killer_id", "victim_id", "player_id")


def prepare_replay(recap: Path, rel: str, names: list[str], char_of: dict[str, int], pad: int = 90) -> str:
    """Copy of a clip replay where each bot sits in the seat of its fixed character (seat i = character i in
    the viewer), padded with `pad` frozen ticks so a kill on the last tick still plays its death effects."""
    src = json.loads((recap / rel).read_text(encoding="utf-8"))
    perm = {s: char_of.get(nm, s) for s, nm in enumerate(names)}
    free = [k for k in range(6) if k not in perm.values()]
    for k in range(6):
        if k not in perm:
            perm[k] = free.pop(0)

    def fix(o):
        if isinstance(o, dict):
            return {k: (perm.get(v, v) if k in IDS and isinstance(v, int) and not isinstance(v, bool) else fix(v))
                    for k, v in o.items()}
        if isinstance(o, list):
            return [fix(x) for x in o]
        return o

    frames = [fix(f) for f in src["frames"]]
    for f in frames:
        f["players"] = sorted(f.get("players", []), key=lambda p: p.get("id", 0))
    last = frames[-1]
    for k in range(1, pad + 1):
        frames.append({**last, "tick": last["tick"] + k, "events": []})
    out = {**src, "frames": frames, "duration_ticks": src.get("duration_ticks", 0) + pad,
           "winner_id": perm.get(src.get("winner_id"), src.get("winner_id"))}
    dst = recap / "video" / "replays" / (Path(rel).stem + ".json")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    return str(dst.relative_to(recap)).replace("\\", "/")


def render_clip(server: str, recap: Path, m: dict, secs: float, rect: dict, out: Path, char_of: dict[str, int]) -> Path:
    rel = prepare_replay(recap, m["file"], m["meta"]["names"], char_of)
    replay = json.loads((recap / rel).read_text(encoding="utf-8"))
    seat = char_of.get(m["meta"]["names"][m["meta"]["seat"]], m["meta"]["seat"])
    t = key_tick(replay, seat, m["clip"])
    n = len(replay["frames"])
    end = min(n - 1, t + int(1.4 * HZ))
    speed = SPEED  # always; a round shorter than the slide loops (see seg_from_still)
    start = max(0, end - int(secs * HZ * speed))
    tag = hashlib.sha1(f"{rel}|{start}|{end}|{rect}|{speed:.2f}|v2".encode()).hexdigest()[:10]
    mp4 = out / f"clip_{slug(Path(rel).stem)}_{tag}.mp4"
    if not mp4.is_file():
        rel_url = "replays/" + str((recap / rel).resolve()).replace("\\", "/").split("/replays/", 1)[1]
        sh(["node", str(HERE / "record_clip.mjs"), server, rel_url, str(mp4), str(start), str(end),
            str(rect["w"]), str(rect["h"]), str(FPS), f"{speed:.3f}"])
    return mp4


def render_broll(server: str, recap: Path, rel: str, secs: float, out: Path) -> Path:
    """Low-res gameplay from the middle of a round, for blurred backgrounds (blur hides the resolution)."""
    replay = json.loads((recap / rel).read_text(encoding="utf-8"))
    n = len(replay["frames"])
    span = int(secs * HZ * SPEED)
    start = max(0, min(n - 1 - span, n // 3))
    end = min(n - 1, start + span)
    tag = hashlib.sha1(f"broll|{rel}|{start}|{end}|{SPEED}".encode()).hexdigest()[:10]
    mp4 = out / f"broll_{slug(Path(rel).stem)}_{tag}.mp4"
    if not mp4.is_file():
        rel_url = "replays/" + str((recap / rel).resolve()).replace("\\", "/").split("/replays/", 1)[1]
        sh(["node", str(HERE / "record_clip.mjs"), server, rel_url, str(mp4), str(start), str(end), "960", "540",
            str(FPS), str(SPEED)])
    return mp4


# ---------------------------------------------------------------------------- segments
def seg_from_still(png: Path, wav: Path | None, secs: float, out: Path, clip: Path | None = None,
                   rect: dict | None = None, art: Path | None = None, art_rect: dict | None = None,
                   broll: Path | None = None) -> None:
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-loop", "1", "-framerate", str(FPS), "-t", f"{secs:.3f}", "-i", str(png)]
    idx = 1
    if broll is not None:
        cmd += ["-stream_loop", "-1", "-i", str(broll)]
        filt = f"[1:v]{BLUR},format=yuv420p[bg];[0:v]format=rgba[fg];[bg][fg]overlay=0:0:shortest=0[base]"
        idx = 2
    else:
        filt = "[0:v]format=yuv420p[base]"
    last = "base"
    if clip is not None and rect:
        cmd += ["-stream_loop", "-1", "-i", str(clip)]
        filt += (f";[{idx}:v]scale={rect['w']}:{rect['h']}[c]"
                 f";[{last}][c]overlay={rect['x']}:{rect['y']}:shortest=0:eof_action=repeat[v{idx}]")
        last = f"v{idx}"
        idx += 1
    if art is not None:
        cmd += ["-i", str(art)]
        ar = art_rect or {"x": 700, "y": 60, "w": 520, "h": 520}
        filt += f";[{idx}:v]scale={ar['w']}:{ar['h']}[a];[{last}][a]overlay={ar['x']}:{ar['y']}[v{idx}]"
        last = f"v{idx}"
        idx += 1
    if wav is not None:
        cmd += ["-i", str(wav)]
        filt += f";[{idx}:a]adelay={int(PAD_IN * 1000)}:all=1,apad,aformat=sample_rates=48000:channel_layouts=stereo[aud]"
    else:
        cmd += ["-f", "lavfi", "-t", f"{secs:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
        filt += f";[{idx}:a]anull[aud]"
    cmd += ["-filter_complex", filt, "-map", f"[{last}]", "-map", "[aud]", "-t", f"{secs:.3f}", "-r", str(FPS),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            str(out)]
    sh(cmd)


def over_broll(src: Path, broll: Path, out: Path) -> None:
    """A transparent explainer (.mov with alpha) composited over blurred gameplay."""
    sh(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-stream_loop", "-1", "-i", str(broll),
        "-filter_complex", f"[1:v]{BLUR},format=yuv420p[bg];[0:v]format=rgba[fg];[bg][fg]overlay=0:0:shortest=1,"
        "fps=30,format=yuv420p[v];[0:a]aformat=sample_rates=48000:channel_layouts=stereo[a]",
        "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "aac",
        "-b:a", "192k", str(out)])


def normalize(src: Path, out: Path) -> None:
    sh(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-vf", "scale=1920:1080,fps=30,format=yuv420p",
        "-af", "aformat=sample_rates=48000:channel_layouts=stereo", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "18", "-c:a", "aac", "-b:a", "192k", str(out)])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recap", type=Path)
    ap.add_argument("--server", default="http://127.0.0.1:8790")
    ap.add_argument("--jobs", type=int, default=3, help="parallel clip renders")
    a = ap.parse_args()
    recap = a.recap.resolve()
    S = json.loads((recap / "stats.json").read_text(encoding="utf-8"))
    R = json.loads((recap / "roasts.json").read_text(encoding="utf-8")) if (recap / "roasts.json").is_file() else {}
    slides_all = json.loads((recap / "slides.json").read_text(encoding="utf-8"))
    # length budget: roasts.json "video": {"skip": [kinds], "bloopers": false}
    vopt = R.get("video", {})
    skip = set(vopt.get("skip", []))
    keep = [i for i, m in enumerate(slides_all) if m["kind"] not in skip
            and not (m["kind"] == "clip" and m["clip"] == "blooper" and not vopt.get("bloopers", True))]
    slides = [slides_all[i] for i in keep]
    work = recap / "video"
    work.mkdir(exist_ok=True)

    sp = recap / "video_script.json"
    if not sp.is_file():
        sp.write_text(json.dumps(default_script(slides, S, R), indent=1), encoding="utf-8")
        print(f"wrote {sp} (edit the narration and re-run to change it)")
    script = json.loads(sp.read_text(encoding="utf-8"))

    print("narration ...", flush=True)
    vo = {}
    for item in script:
        if item["lines"]:
            d = work / "vo" / f"slide_{item['slide']:02d}"
            durs = narrate(item["lines"], d)
            vo[item["slide"]] = (d / "narration.wav", sum(durs))

    print("stills ...", flush=True)
    deck_url = f"{a.server}/replays/" + str(recap).replace("\\", "/").split("/replays/", 1)[1] + "/index.html"
    stills = work / "stills"
    clear = [i for i, m in enumerate(slides) if m["kind"] in BROLL_KINDS]
    clear_all = [keep[i] for i in clear]
    sh(["node", str(HERE / "stills.mjs"), deck_url, str(len(slides_all)), str(stills), ",".join(map(str, clear_all))])
    rects_all = json.loads((stills / "rects.json").read_text(encoding="utf-8"))
    arts_all = json.loads((stills / "arts.json").read_text(encoding="utf-8")) if (stills / "arts.json").is_file() else {}
    rects = {str(i): rects_all.get(str(j)) for i, j in enumerate(keep)}
    arts = {str(i): arts_all.get(str(j)) for i, j in enumerate(keep)}
    for i, j in enumerate(keep):  # still files are numbered by deck slide; renumber to the kept order
        src = stills / f"slide_{j:02d}.png"
        if src.is_file():
            src.replace(stills / f"keep_{i:02d}.png")

    secs = {i: max(MIN_SLIDE, PAD_IN + vo[i][1] + PAD_OUT) if i in vo else MIN_SLIDE for i in range(len(slides))}
    char_of = {n: k for k, n in enumerate(S["meta"]["order"])}  # fixed character per bot, matching the deck
    print("clips ...", flush=True)
    clips: dict[int, Path] = {}
    with ThreadPoolExecutor(a.jobs) as ex:
        futs = {i: ex.submit(render_clip, a.server, recap, m, secs[i], rects[str(i)], work, char_of)
                for i, m in enumerate(slides) if m["kind"] == "clip" and rects.get(str(i))}
        for i, f in futs.items():
            clips[i] = f.result()

    print("b-roll ...", flush=True)
    pool = [m["file"] for m in slides if m["kind"] == "clip"]
    hl = {m["bot"]: m["file"] for m in slides if m["kind"] == "clip" and m["clip"] == "highlight"}
    want: dict[int, str] = {}
    for k, i in enumerate(clear):
        m = slides[i]
        want[i] = hl.get(m.get("bot")) or pool[k % len(pool)]
    brolls: dict[int, Path] = {}
    with ThreadPoolExecutor(a.jobs) as ex:
        bf = {i: ex.submit(render_broll, a.server, recap, rel, secs[i], work) for i, rel in want.items() if pool}
        for i, f in bf.items():
            brolls[i] = f.result()

    print("explainers ...", flush=True)
    import os
    os.environ["EXPLAINER_MAX_S"] = str(vopt.get("explainer_max_seconds", 30))
    expl: dict[str, Path] = {}
    for f in sorted((recap / "explainers").glob("*.py")) if (recap / "explainers").is_dir() else []:
        bot = next((n for n in S["bots"] if slug(n) == f.stem or slug(S["bots"][n]["owner"]) == f.stem), None)
        if bot is None:
            print(f"  {f.name}: no bot matches; name it after the bot or owner (slug)")
            continue
        od = work / "explainers" / f.stem
        mp4 = next(iter(sorted(od.glob("explainer.m*"))), od / "explainer.mp4")
        src_hash = hashlib.sha1(f.read_bytes() + (HERE / "explainers" / "kit.py").read_bytes()).hexdigest()
        stale = not mp4.is_file() or not (od / "hash").is_file() or (od / "hash").read_text() != src_hash
        if stale:
            sh([sys.executable, str(HERE / "render_explainer.py"), str(f), str(od)])
            (od / "hash").write_text(src_hash)
            mp4 = next(iter(sorted(od.glob("explainer.m*"))))
        expl[bot] = mp4

    comp = None
    if R.get("comparison"):
        print("comparison ...", flush=True)
        od = work / "explainers" / "_comparison"
        od.mkdir(parents=True, exist_ok=True)
        cj = od / "compare.json"
        cj.write_text(json.dumps({"lines": R["comparison"]}), encoding="utf-8")
        import os
        os.environ["STATS_JSON"] = str(recap / "stats.json")
        os.environ["COMPARE_JSON"] = str(cj)
        os.environ["EXPLAINER_MAX_S"] = "45"  # the head-to-head may run longer than one person's overview
        src = HERE / "explainers" / "comparison.py"
        h = hashlib.sha1(src.read_bytes() + cj.read_bytes() + (recap / "stats.json").read_bytes()
                         + (HERE / "explainers" / "kit.py").read_bytes()).hexdigest()
        comp = next(iter(sorted(od.glob("explainer.m*"))), None)
        if comp is None or not (od / "hash").is_file() or (od / "hash").read_text() != h:
            sh([sys.executable, str(HERE / "render_explainer.py"), str(src), str(od)])
            (od / "hash").write_text(h)
            comp = next(iter(sorted(od.glob("explainer.m*"))))
        os.environ.pop("EXPLAINER_MAX_S", None)
    first_chart = next((i for i, m in enumerate(slides) if m["kind"] in ("grid", "latency", "scatter", "style", "award", "champion")), len(slides))

    print("segments ...", flush=True)
    segs: list[Path] = []
    for i, m in enumerate(slides):
        if i == first_chart and comp is not None:
            n = work / "seg_comparison.mp4"
            if comp.suffix == ".mov" and pool:
                dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                            "csv=p=0", str(comp)], capture_output=True, text=True, check=False).stdout or 30)
                over_broll(comp, render_broll(a.server, recap, pool[-1], dur, work), n)
            else:
                normalize(comp, n)
            segs.append(n)
        seg = work / f"seg_{i:02d}.mp4"
        art = None  # award art is part of the deck slide itself now
        seg_from_still(stills / f"keep_{i:02d}.png", vo[i][0] if i in vo else None, secs[i], seg,
                       clips.get(i), rects.get(str(i)), art, arts.get(str(i)), brolls.get(i))
        segs.append(seg)
        if m["kind"] == "who" and m.get("bot") in expl:
            n = work / f"seg_{i:02d}_explainer.mp4"
            src = expl[m["bot"]]
            if src.suffix == ".mov":  # transparent: composite over this bot's blurred gameplay
                dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                            "csv=p=0", str(src)], capture_output=True, text=True, check=False).stdout or 30)
                rel = hl.get(m["bot"]) or (pool[0] if pool else None)
                if rel:
                    over_broll(src, render_broll(a.server, recap, rel, dur, work), n)
                else:
                    normalize(src, n)
            else:
                normalize(src, n)
            segs.append(n)

    lst = work / "concat.txt"
    lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in segs), encoding="utf-8")
    final = work / "recap.mp4"
    sh(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
        "-movflags", "+faststart", str(final)])
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(final)],
                         capture_output=True, text=True, check=False).stdout.strip()
    print(f"\n{final}  ({float(dur or 0) / 60:.1f} min)")
    if float(dur or 0) > float(vopt.get("max_seconds", 1e9)):
        print(f"WARNING: over the {vopt['max_seconds']}s budget: trim narration or add kinds to video.skip")
    return 0


if __name__ == "__main__":
    sys.exit(main())
