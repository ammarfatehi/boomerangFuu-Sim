#!/usr/bin/env python3
"""Narration TTS, cached by text. Default: Microsoft neural voices via edge-tts (TTS_ENGINE=edge, TTS_VOICE
en-US-AvaNeural); TTS_ENGINE=gemini uses Gemini TTS (voice Kore; needs GEMINI_API_KEY and billing).

    python narrate.py lines.json out_dir            # lines.json: {"lines": ["...", ...]}
    -> out_dir/beat_00.wav ..., out_dir/narration.wav (beats back to back, GAP s apart), out_dir/beats.json

beats.json {"durations": [...]} is what BeatScene (explainers/kit.py) and the video composer pace to.
Needs GEMINI_API_KEY (user environment on Windows is read too).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

ENGINE = os.environ.get("TTS_ENGINE", "edge")
MODEL = os.environ.get("TTS_MODEL", "gemini-2.5-flash-preview-tts" if ENGINE == "gemini" else "edge")
VOICE = os.environ.get("TTS_VOICE", "Kore" if ENGINE == "gemini" else "en-US-AvaNeural")
EDGE_RATE = os.environ.get("TTS_RATE", "-5%")
STYLE = os.environ.get("TTS_STYLE", "Read this in a flat, dry, deadpan General American accent, like a bored "
                                     "late-night TV narrator. Never a British accent. Do not add words")
GAP = 0.35
RATE = 24000
CACHE = Path(os.environ.get("TTS_CACHE", Path.home() / ".bfu" / "tts_cache"))


def api_key() -> str:
    k = os.environ.get("GEMINI_API_KEY")
    if not k and os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
            k = winreg.QueryValueEx(h, "GEMINI_API_KEY")[0]
    if not k:
        sys.exit("GEMINI_API_KEY is not set")
    return k


def _call(prompt: str) -> bytes:
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseModalities": ["AUDIO"],
                                 "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": VOICE}}}}}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    for attempt in range(12):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                         headers={"x-goog-api-key": api_key(), "Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=300))
            return base64.b64decode(d["candidates"][0]["content"]["parts"][0]["inlineData"]["data"])
        except urllib.error.HTTPError as exc:
            wait = 20.0
            try:  # honour the server's retryDelay ("37s") on 429
                info = json.loads(exc.read().decode())
                for det in info.get("error", {}).get("details", []):
                    if "retryDelay" in det:
                        wait = float(str(det["retryDelay"]).rstrip("s")) + 1
                if exc.code == 429 and "PerDay" in json.dumps(info):
                    sys.exit("Gemini TTS daily quota is used up (free tier). Enable billing on the key's project.")
            except (ValueError, AttributeError):
                pass
            print(f"  tts {exc.code}, retry in {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)
        except (urllib.error.URLError, KeyError, TimeoutError) as exc:
            print(f"  tts error {exc}, retry", file=sys.stderr)
            time.sleep(10)
    sys.exit("TTS kept failing")


def tts_pcm(text: str) -> bytes:
    key = hashlib.sha1(f"{MODEL}|{VOICE}|{STYLE}|{text}".encode()).hexdigest()
    f = CACHE / f"{key}.pcm"
    if f.is_file():
        return f.read_bytes()
    pcm = _call(f"{STYLE}: {text}")
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pcm)
    return pcm


def _silences(pcm: bytes, win: float = 0.02, thresh: int = 350, min_len: float = 0.3) -> list[tuple[int, int]]:
    """(start_sample, end_sample) of quiet runs >= min_len."""
    import array
    a = array.array("h", pcm)
    w = int(win * RATE)
    runs, start = [], None
    for i in range(0, len(a) - w, w):
        quiet = max(abs(x) for x in a[i:i + w]) < thresh
        if quiet and start is None:
            start = i
        elif not quiet and start is not None:
            if i - start >= min_len * RATE:
                runs.append((start, i))
            start = None
    return runs


def tts_batch(lines: list[str]) -> list[bytes]:
    """All lines in ONE request (the free tier allows only a few requests a minute), split at the pauses."""
    cached = [CACHE / (hashlib.sha1(f"{MODEL}|{VOICE}|{STYLE}|{t}".encode()).hexdigest() + ".pcm") for t in lines]
    if all(f.is_file() for f in cached):
        return [f.read_bytes() for f in cached]
    if len(lines) == 1:
        return [tts_pcm(lines[0])]
    script = "\n\n[long pause]\n\n".join(lines)
    prompt = (f"{STYLE}. Read the following lines in order. Between lines, stay completely silent for two full "
              f"seconds where it says [long pause]; never say the words 'long pause':\n\n{script}")
    for attempt in range(3):
        pcm = _call(prompt)
        runs = sorted(_silences(pcm), key=lambda r: r[1] - r[0], reverse=True)[:len(lines) - 1]
        if len(runs) == len(lines) - 1:
            cuts = sorted((s + e) // 2 for s, e in runs)
            bounds = [0, *cuts, len(pcm) // 2]
            parts = [pcm[2 * a:2 * b] for a, b in zip(bounds[:-1], bounds[1:])]
            # sanity: each part's length should roughly track its line's length
            rate = [len(p) / 2 / RATE / max(len(t), 1) for p, t in zip(parts, lines)]
            if max(rate) < 4 * min(rate):
                CACHE.mkdir(parents=True, exist_ok=True)
                for f, p in zip(cached, parts):
                    f.write_bytes(p)
                return parts
        print(f"  batch split failed (attempt {attempt + 1}), retrying", file=sys.stderr)
    print("  falling back to one request per line", file=sys.stderr)
    return [tts_pcm(t) for t in lines]


def write_wav(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)


def trim(pcm: bytes, thresh: int = 300) -> bytes:
    """Strip leading/trailing near-silence (Gemini pads a little)."""
    import array
    a = array.array("h", pcm)
    i, j = 0, len(a)
    while i < j and abs(a[i]) < thresh:
        i += 1
    while j > i and abs(a[j - 1]) < thresh:
        j -= 1
    pad = int(0.05 * RATE)
    return a[max(0, i - pad):min(len(a), j + pad)].tobytes()


def edge_pcm(text: str) -> bytes:
    key = hashlib.sha1(f"edge|{VOICE}|{EDGE_RATE}|{text}".encode()).hexdigest()
    f = CACHE / f"{key}.pcm"
    if f.is_file():
        return f.read_bytes()
    import asyncio
    import tempfile

    import edge_tts
    with tempfile.TemporaryDirectory() as tmp:
        mp3 = Path(tmp) / "a.mp3"
        for attempt in range(4):
            try:
                asyncio.run(edge_tts.Communicate(text, VOICE, rate=EDGE_RATE).save(str(mp3)))
                break
            except Exception as exc:  # noqa: BLE001 - network hiccup
                print(f"  edge-tts retry: {exc}", file=sys.stderr)
                time.sleep(3 * (attempt + 1))
        pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(mp3), "-f", "s16le", "-ac", "1", "-ar", str(RATE), "-"],
                             capture_output=True, check=True).stdout
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pcm)
    return pcm


SAY = {r"\bpytest\b": "pie test", r"\bnumpy\b": "num pie", r"\bpufferlib\b": "puffer lib", r"\bMickbot\b": "Mick-bot",
       r"\bp99\b": "p ninety-nine", r"\bp95\b": "p ninety-five", r"\bms\b": "milliseconds", r"\bFFA\b": "free for all",
       r"\bRL\b": "R L", r"\bPPO\b": "P P O", r"\bMLP\b": "M L P", r"\bCNNs?\b": "C N N", r"\bLSTM\b": "L S T M"}


def speakable(t: str) -> str:
    """Text as it should be said: 1.8M -> 1.8 million, snake_case -> words, known names spelled out."""
    import re
    t = re.sub(r"(\d+(?:\.\d+)?)\s?M\b", r"\1 million", t)
    t = re.sub(r"(\d+(?:\.\d+)?)\s?[kK]\b", r"\1 thousand", t)
    t = re.sub(r"(\d+(?:\.\d+)?)\s?B\b", r"\1 billion", t)
    t = re.sub(r"(\w)_(\w)", r"\1 \2", t)
    for pat, rep in SAY.items():
        t = re.sub(pat, rep, t)
    return t


def narrate(lines: list[str], out: Path) -> list[float]:
    lines = [speakable(x) for x in lines]
    out.mkdir(parents=True, exist_ok=True)
    if ENGINE == "gemini":
        pcms = [trim(p) for p in tts_batch(lines)]
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(6) as ex:
            pcms = [trim(p) for p in ex.map(edge_pcm, lines)]
    durs, whole = [], b""
    silence = b"\0\0" * int(GAP * RATE)
    for k, pcm in enumerate(pcms):
        write_wav(out / f"beat_{k:02d}.wav", pcm)
        d = len(pcm) / 2 / RATE + GAP
        durs.append(round(d, 3))
        whole += pcm + silence
    write_wav(out / "narration.wav", whole)
    (out / "beats.json").write_text(json.dumps({"durations": durs, "lines": lines}, indent=1), encoding="utf-8")
    return durs


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    lines = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["lines"]
    d = narrate(lines, Path(sys.argv[2]))
    print(f"{len(d)} beats, {sum(d):.1f}s -> {sys.argv[2]}")
