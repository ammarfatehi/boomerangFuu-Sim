"""The game's sound effects and music, played by its own FMOD library and written out for the viewer.

    uv run --no-project --with numpy --with soundfile scripts/extract/sounds.py        # Windows, about a minute

Reads your own installed copy of Boomerang Fu; the result goes to ~/.bfu/visuals/sounds and must not be shared or
committed. Each event is played several times, because the game picks and detunes its samples at random. Events are
recorded 60 units straight ahead of the ear with the distance loss taken out again, so 1.0 is the level at the ear.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fmod_offline import BLOCK, RATE, STOPPED, Player  # noqa: E402

GAMES = [Path(d) / "SteamLibrary/steamapps/common/Boomerang Fu" for d in ("C:/", "D:/", "E:/", "F:/")]
GAMES.append(Path("C:/Program Files (x86)/Steam/steamapps/common/Boomerang Fu"))
NEAR, FAR, HERE = 5.0, 400.0, 60.0


def loss(d: float) -> float:
    """FMOD's linear-squared rolloff between the events' minimum and maximum distance."""
    return float(((FAR - min(max(d, NEAR), FAR)) / (FAR - NEAR)) ** 2)


PLAYERS = range(6)
RICO = (0.2, 0.5, 0.75, 0.86, 0.91, 0.95, 0.98, 1.0)  # loudness climbs steeply near full speed
MATERIALS = ("stone", "bamboo", "tree", "wood", "shrub", "metal", "metal_hollow", "disc")
# event -> (takes of each, the parameter settings to record)
ONCE: dict[str, tuple[int, list[dict[str, float]]]] = {
    **{
        f"combat/{e}": (n, [{}])
        for e, n in dict(
            block_disc=5, block_melee=5, catch=6, dash=6, dash_end=5, dash_slam=5, disarm=5, disarm_hit=5, disc_spawn=4,
            drill_impact=4, faceplant=4, fire_extinguish=3, fire_ignite=3, hop=5, melee=6, spawnin_land=5, spawnin_whoosh=5, tram_hit=3, footstep_bull=4,
        ).items()
    },
    "combat/throw": (4, [{"aimPower": v / 4} for v in range(5)]),
    "combat/footstep": (5, [{"pitch": 2.0 * p} for p in PLAYERS]),
    **{f"death/{e}": (4, [{}]) for e in ("burnt", "exploded", "outofbounds", "shatter", "sliced", "sliced_coffee", "spill_liquid", "splash_medium", "squished", "squished_small")},
    "death/outofbounds_warning": (1, [{"pitch": v / 8} for v in range(9)]),
    **{f"environment/disc_rico_{m}": (3, [{"velocity": v} for v in RICO]) for m in MATERIALS},
    **{
        f"environment/{e}": (n, [{}])
        for e, n in dict(
            break_chair=3, break_crate=4, break_vase=4, cloud_puff=3, cloud_puff_mini=3, firecell_start=2, floor_sink=4, floor_rise=4,
            manhole_enter=3, manhole_exit=3, moving_obstacle_stop=4, splash_small=4, switch=4, teleportal=4, teleportal_disc=4, gondola_sink=3, bull_snort=3, tram_bell=3, gong=3,
        ).items()
    },
    **{
        f"powerups/{e}": (3, [{}])
        for e in (
            "battle_royale", "collect_power", "dashthroughwalls_in", "dashthroughwalls_out", "decoy_die", "decoy_spawn", "destroy_power",
            "explosion", "explosion_fire", "explosion_ice", "explosion_mini", "explosion_mini_fire", "explosion_mini_ice", "explosion_mini_muted",
            "explosion_muted", "ice_freeze", "multidisc_burst", "shield_off", "shield_on", "teleport", "unfreeze",
        )
    },
    "powerups/grenade_blink": (1, [{"counter": float(c)} for c in range(13)]),
    # the screens between rounds; these have no place in the arena
    "ui/add_point": (1, [{"playerID": float(p)} for p in PLAYERS]),
    **{
        f"ui/{e}": (2, [{}])
        for e in (
            "circlewipe_victory", "crown_move", "doublekill", "matchend_show_award_loser", "matchend_show_award_winner", "matchend_show_player",
            "matchend_show_winner", "matchend_victory", "matchend_victory_whoosh", "remove_point", "roundtitle_go", "roundtitle_other",
            "roundtitle_ready", "show", "show_alert", "winning_point",
        )
    },
    # the menus
    "ui/join": (1, [{"playerID": float(p)} for p in PLAYERS]),
    **{f"ui/{e}": (2, [{}]) for e in ("add_bot", "back", "fight", "nope", "off", "on", "remove_bot", "select", "shake", "slider", "submit")},
    "music/sting_victory": (1, [{}]),
}
FLAT = ("atmos/", "ui/", "music/")  # in stereo as they are; everything else is placed by the viewer
# event -> settings recorded as layers that start together; the viewer blends between neighbours
LOOPS: dict[str, list[dict[str, float]]] = {
    "combat/fire_loop": [{}],
    "combat/drill": [{}],
    "combat/telekinesis": [{"pitch": p * 1.5 + 0.25, "velocity": v} for p in PLAYERS for v in (0.0, 0.5, 1.0)],
    "environment/wet_floor": [{"velocity": v} for v in (0.0, 0.25, 0.5, 0.75, 1.0)],
    **{f"environment/moving_floor{e}": [{"velocity": v} for v in (0.2, 0.3)] for e in ("",)},
    "environment/moving_floor_tram": [{}],  # the trams' sounds take no speed
    "environment/moving_obstacle_tram": [{}],
    **{f"environment/moving_obstacle{e}": [{"velocity": v} for v in (0.0, 0.05, 0.1, 0.2, 0.4)] for e in ("", "_butter")},
    "environment/floor_cracking": [{}],
    "environment/icecell_loop": [{}],
    "environment/firecell_loop": [{"intensity": v} for v in (0.0, 0.5, 1.0)],
    **{f"atmos/{e}": [{}] for e in ("autumn", "clouds", "jungle", "mountains", "pond", "rooftop")},
}
LOOP_IN, LOOP_LEN, FADE = 1.0, 5.0, 0.12
# sliding walls: (time before it moves, time it takes), both in the maps we have
WALLS = ((0.35, 1.0), (0.2, 0.2))
AUDIO_CURVE = ((0.0, 0.8, 0.4, 0.4), (0.49, 1.0, 0.0, 0.0), (1.0, 0.0, -5.67, -5.67))


def curve(t: float) -> float:
    """MovingObstacle.audioCurve, a Unity AnimationCurve: (time, value, slope in, slope out)."""
    if t >= 1:
        return AUDIO_CURVE[-1][1]
    for (t0, v0, _, m0), (t1, v1, m1, _) in zip(AUDIO_CURVE, AUDIO_CURVE[1:]):
        if t <= t1:
            d = t1 - t0
            s = max(0.0, (t - t0) / d)
            return (2 * s**3 - 3 * s**2 + 1) * v0 + (s**3 - 2 * s**2 + s) * d * m0 + (3 * s**2 - 2 * s**3) * v1 + (s**3 - s**2) * d * m1
    return 0.0


def wall_sound(pre: float, move: float) -> Any:
    return lambda t: {"velocity": (t / pre) ** 4 * 0.8 if t < pre else max(0.0, curve((t - pre) / move))}


def recall_sound(t: float) -> dict[str, float]:
    return {"retrieveCharge": min(1.0, t / 4)}  # Player.retrieveChargeDuration


def trimmed(y: np.ndarray) -> np.ndarray:
    peak = float(np.abs(y).max())
    keep = np.nonzero(np.abs(y).max(1) > max(peak * 0.0015, 2e-4))[0]
    y = y[: keep[-1] + 1].copy() if len(keep) else y[:1].copy()
    n = min(len(y), 480)
    y[-n:] *= np.linspace(1, 0, n)[:, None]
    return y


def looped(y: np.ndarray, a: int, b: int, n: int) -> np.ndarray:
    """Cut at b so that jumping back to a is seamless: the end fades into what comes before a."""
    y = y[:b].copy()
    w = np.linspace(0, 1, n)[:, None]
    y[b - n : b] = y[b - n : b] * np.sqrt(1 - w) + y[a - n : a] * np.sqrt(w)
    return y


def perform(events: list[str], data: str, headroom: float) -> tuple[np.ndarray, list[tuple[str, dict[str, Any], tuple[int, int]]], dict[str, int | None]]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        p = Player(Path(data), Path(tmp) / "all.wav", headroom)
        plan: list[tuple[str, dict[str, Any], tuple[int, int]]] = []
        for e in events:
            if e in ONCE:
                takes, settings = ONCE[e]
                for s in settings:
                    for _ in range(takes):
                        plan.append((e, {"params": s}, p.play(f"event:/{e}", **({"seconds": 20.0} if e.startswith("music/") else {}), **s)))
            elif e == "combat/retrieve":
                for i in PLAYERS:
                    s = {"pitch": i * 1.5 + 0.25}
                    plan.append((e, {"params": s, "loop": [5.0, 8.0]}, p.play(f"event:/{e}", seconds=8.1, automate=recall_sound, **s)))
            elif e == "wall_move":
                for pre, move in WALLS:
                    for _ in range(2):
                        plan.append((e, {"params": {"pre": pre, "move": move}}, p.play("event:/environment/moving_obstacle", cut=pre + move, automate=wall_sound(pre, move))))
            else:
                for s in LOOPS[e]:
                    end = LOOP_IN + LOOP_LEN
                    plan.append((e, {"params": s, "loop": [LOOP_IN, end]}, p.play(f"event:/{e}", seconds=end + 0.1, **s)))
            if e in LOOPS or e == "combat/retrieve":
                # how it dies away when the game stops it
                plan.append((e, {"fade": 1.5}, p.play(f"event:/{e}", cut=1.5, **(LOOPS[e][-1] if e in LOOPS else {"retrieveCharge": 0.5}))))
        most = {e: p.most(f"event:/{e}") for e in events if e != "wall_move"}
        return p.close(), plan, most


def render(args: tuple[list[str], str, str]) -> list[dict[str, Any]]:
    events, data, out = args
    # the writer has 16 bits: loud sounds clip at full level (as they do in the game), faint ones drown in noise when low
    low, plan_low, most = perform(events, data, 0.1)
    full, plan, _ = perform(events, data, 1.0)
    made = []
    for e in events:
        flat = e.startswith(FLAT)
        clips, sound, at, fade = [], [], 0, None
        for (name, info, (a, b)), (_, _, (a_low, b_low)) in zip(plan, plan_low):
            if name != e:
                continue
            y = full[a * BLOCK : b * BLOCK]
            if np.abs(y).max() > 0.98:
                y = low[a_low * BLOCK : b_low * BLOCK]
            y = y if flat else y.mean(1, keepdims=True) * np.sqrt(2) / loss(HERE)
            if "fade" in info:
                k = int(info["fade"] * RATE)
                before = np.sqrt((y[k - 9600 : k] ** 2).mean()) + 1e-9
                level = np.sqrt((y[k:][: (len(y) - k) // 480 * 480].reshape(-1, 480 * y.shape[1]) ** 2).mean(1)) / before
                quiet = np.nonzero(level > 0.05)[0]
                fade = round((quiet[-1] + 1) / 100, 2) if len(quiet) else 0.02
                continue
            if "loop" in info:
                a2, b2 = (int(v * RATE) for v in info["loop"])
                y = looped(y, a2, b2, int(FADE * RATE))
            else:
                y = trimmed(y)
            peak = float(np.abs(y).max())
            if peak < 1e-4:
                y, peak = y[:480], 1e-4
            sound.append(np.round(y / peak * 32000).astype(np.int16))
            clips.append({"at": at, "len": len(y), "gain": round(peak * 32768 / 32000, 5), **info})
            at += len(y)
        # bare 16-bit samples; not .wav, because download managers snatch those from the browser
        name = e.replace("/", "_") + ".dat"
        (Path(out) / name).write_bytes(np.concatenate(sound).tobytes())
        made.append({"event": e, "file": name, "clips": clips, **({"fade": fade} if fade is not None else {}), **({"most": most[e]} if most.get(e) else {})})
    return made


# AudioManager.gameplayMusicPlaylist; its "roundEnd", "sting" and "timeScale" settings do nothing to them in the shipped game
SONGS = ("skulls", "trap", "stepup", "flutey", "shuffle", "jungle", "surf")


def tape(path: str, data: str, **params: float) -> tuple[np.ndarray, float, float, float]:
    """A song from its start until it has begun to repeat: the sound, when it jumped back, by how much, and its fade when stopped."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        p = Player(Path(data), Path(tmp) / "song.wav", 0.4)
        i = p.start(path, **params)
        a, last, back = p.n, 0, None
        while back is None or (p.n - a) * BLOCK / RATE < back[0] + 8:
            p.update()
            if p.n - a < 12:
                time.sleep(0.05)  # it comes from the disk, in real time
            here, t = p.position(i), (p.n - a) * BLOCK / RATE
            if back is None and last - here > 60_000 and t > (last - here) / 1000:
                back = (t, (last - here) / 1000)
            last = here
            if t > 400:
                raise SystemExit(f"{path} does not repeat")
        end = p.n
        p.stop(i)
        while p.state(i) != STOPPED:
            p.update()
        fade = (p.n - end) * BLOCK / RATE
        return p.close()[a * BLOCK : end * BLOCK], *back, round(fade, 2)


def shift(a: np.ndarray, b: np.ndarray, most: int) -> int:
    """By how many samples b is later than a."""
    n = 1 << int(np.ceil(np.log2(len(a) + most)))
    c = np.fft.irfft(np.conj(np.fft.rfft(a.mean(1), n)) * np.fft.rfft(b.mean(1), n), n)
    c[most + 1 : n - most] = -np.inf
    k = int(c.argmax())
    return k - n if k > n // 2 else k


def song(args: tuple[str, str, str]) -> tuple[str, dict[str, Any]]:
    import soundfile

    name, data, out = args
    path, params = ("event:/music/menu", {"musicSection": 1.0}) if name == "menu" else (f"event:/music/gameplay_{name}", {})
    # songs are streamed from the disk while they play; one that came too late leaves a gap, so two takes must agree
    y, jump, length, fade = tape(path, data, **params)
    for _ in range(4):
        z, jump2, length2, _ = tape(path, data, **params)
        k = shift(y[RATE : 6 * RATE], z[RATE : 6 * RATE], RATE)
        u, v = y[max(0, -k) :], z[max(0, k) :]
        n = min(len(u), len(v))
        if np.abs(u[RATE // 2 : n] - v[RATE // 2 : n]).max() < 0.01:
            break
        y, jump, length = z, jump2, length2
    else:
        raise SystemExit(f"{path}: no two takes are alike")
    # the exact length of the loop: what comes after the jump is what came one loop earlier
    guess, at = int(length * RATE), int((jump + 2) * RATE)
    loop = guess + shift(y[at - guess : at - guess + 4 * RATE], y[at : at + 4 * RATE], RATE // 5)
    off = float(np.abs(y[at : at + 4 * RATE] - y[at - loop : at - loop + 4 * RATE]).max())
    if off > 0.02:
        raise SystemExit(f"{path}: the loop does not close ({off:.3f})")
    y = y[: at + RATE]
    peak = float(np.abs(y).max())
    file = f"music_{name}.dat"
    with soundfile.SoundFile(Path(out) / file, "w", RATE, 2, format="OGG", subtype="VORBIS", compression_level=0.4) as f:
        for i in range(0, len(y), RATE):  # libsndfile crashes on long pieces
            f.write(y[i : i + RATE] / peak * 0.9)
    return name, {"file": file, "gain": round(peak / 0.9, 4), "loop": [round((at - loop) / RATE, 6), round(at / RATE, 6)], "fade": fade}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game", type=Path, default=next((g for g in GAMES if g.is_dir()), None))
    ap.add_argument("--out", type=Path, default=Path(os.environ.get("BFU_VISUALS", Path.home() / ".bfu/visuals")) / "sounds")
    a = ap.parse_args()
    if a.game is None or not (a.game / "Boomerang Fu_Data").is_dir():
        raise SystemExit("Boomerang Fu not found; pass --game DIR")
    a.out.mkdir(parents=True, exist_ok=True)
    data = str(a.game / "Boomerang Fu_Data")
    events = [*ONCE, "combat/retrieve", "wall_move", *LOOPS]
    jobs = 4
    with ProcessPoolExecutor(jobs) as ex:
        made = [m for part in ex.map(render, [(events[i::jobs], data, str(a.out)) for i in range(jobs)]) for m in part]
    with ProcessPoolExecutor(jobs) as ex:
        songs = dict(ex.map(song, [(n, data, str(a.out)) for n in (*SONGS, "menu")]))
    index = {
        "music": {"songs": [songs[n] for n in SONGS], "menu": songs["menu"]},
        "rate": RATE,
        "near": NEAR,
        "far": FAR,
        "events": {m.pop("event"): m for m in sorted(made, key=lambda m: m["event"])},
    }
    (a.out / "index.json").write_text(json.dumps(index, separators=(",", ":")), encoding="utf-8")
    size = sum(f.stat().st_size for f in a.out.glob("*.dat")) / 1e6
    print(f"{len(songs)} songs, {len(events)} sounds, {sum(len(m['clips']) for m in made)} recordings, {size:.0f} MB -> {a.out}")


if __name__ == "__main__":
    main()
