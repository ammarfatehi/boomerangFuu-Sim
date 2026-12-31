"""ONLY FOR K2's OLD COPY. A bot that `bfu play` or `bfu add` makes since Speed 9 is fast by itself (fastbot.py).
Make a copy of the match bot fast for the game on this PC: python allen_bot/boost/apply.py ~/.bfu/bots_k2/k2_bot [--lib BUILT_LIBRARY]

The match bot is numpy, about 5 ms a tick, and skipping a round in the viewer waits for it. This gives a copy of it (a folder named as its package, such as k2_bot)
the Rust inputs and net of training (fastpath.py, fastinputs.py, fastfeat.py, boost.py) and its own compiled `_sim_core`, so main's simulator needs none of our code.
K2: 5.4 -> 1.0-1.4 ms a tick, 18 games on nine maps move for move as before. <PACKAGE>_NUMPY=1 (K2_NUMPY=1 for k2_bot) or no compiled file: numpy.
For bots copied up to K2 (Dec 28); a newer copy, whose features.py already has `fast`, is refused until the edits below are adapted.
The folder is edited in place: copy it first, and on Windows stop the server that plays the bot. Every edit must fit exactly once, or nothing is written."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

FEATURES = [
('''    def __init__(self, num_agents: int = 1, frame_stack: int = FRAME_STACK,''','''    fast = None  # the same in Rust (fastinputs.py)

    def __init__(self, num_agents: int = 1, frame_stack: int = FRAME_STACK,'''),
('''        self.opp_oob_dur[m] = OOB_DUR_S

    def _kills''','''        self.opp_oob_dur[m] = OOB_DUR_S
        if self.fast is not None:
            self.fast.core.reset(m)

    def _kills'''),
('''            self.reset_mask(reset_mask)

        alive = np.ones''','''            self.reset_mask(reset_mask)
        if self.fast is not None:
            return self.fast.transform(self, np.ascontiguousarray(obs), arena_wh, alive_mask, np.zeros(M, np.int64) if arena_indices is None else arena_indices, arena_centers, oob_side, recall, held)

        alive = np.ones'''),
]

SUBMISSION = [
('''        self._im2col: dict = {}
        self.reset()
''','''        self._im2col: dict = {}
        from {pkg} import boost
        self._boost, self._maps, self._maps_cache = boost if boost.available() else None, None, {}
        self.reset()
'''),
('''                self._zonenav = ZoneNav([map_info], cache_size=4096)
                if self.path_w == 5:''','''                self._zonenav = ZoneNav([map_info], cache_size=4096) if self._boost is None else self._boost.zonenav(map_info)
                if self.path_w == 5 and self._boost is None:'''),
('''        self.last = np.zeros(5, dtype=np.float32)

    def observe_map''','''        self.last = np.zeros(5, dtype=np.float32)
        if self._boost is not None:
            self._boost.attach(self, aid if isinstance(aid, str) else None)

    def observe_map'''),
('''        return self._mapgrid.build(np.zeros(1, np.int64), raw[None]''','''        if self._maps is not None:
            return self._maps.grid(raw, mw, sw, pb)
        return self._mapgrid.build(np.zeros(1, np.int64), raw[None]'''),
('''self._maps_cache = boost if boost.available() else None, None, {}
''','''self._maps_cache = boost if boost.available() else None, None, {}
        self._fastnet = boost.net(self) if self._boost is not None else None
'''),
('''        hid = self._encode_features(feat)
        if self.core:
            hid = self._remember(hid)
        out = [self._lin(f"actor_heads.{k}", hid) for k in range(len(NVEC))]
''','''        if self._fastnet is not None:
            out = self._boost.heads(self, feat)
        else:
            hid = self._encode_features(feat)
            if self.core:
                hid = self._remember(hid)
            out = [self._lin(f"actor_heads.{k}", hid) for k in range(len(NVEC))]
'''),
]


def edited(path: Path, pairs, pkg: str) -> str:
    text = path.read_text(encoding="utf-8")
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"{path.name}: this version of the bot does not fit ({text.count(old)}x): {old.strip().splitlines()[0]}")
        text = text.replace(old, new.replace("{pkg}", pkg))
    return text


def build() -> Path:
    out = ROOT / "target" / "boost"
    subprocess.run(["cargo", "build", "--release", "--manifest-path", str(ROOT / "sim_core" / "Cargo.toml"), "--target-dir", str(out)], check=True)
    name = {"win32": "sim_core.dll", "darwin": "libsim_core.dylib"}.get(sys.platform, "libsim_core.so")
    return out / "release" / name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("bot", type=Path)
    ap.add_argument("--lib", type=Path, help="a built sim_core library, instead of building it (minutes)")
    a = ap.parse_args()
    bot, pkg = a.bot.expanduser().resolve(), a.bot.expanduser().resolve().name
    if (bot / "boost.py").exists():
        raise SystemExit(f"{bot} already has it")
    if not (bot / "submission_v2.py").exists() or bot == HERE.parent:
        raise SystemExit(f"{bot} is not a copy of the match bot")
    new = {"features.py": edited(bot / "features.py", FEATURES, pkg), "submission_v2.py": edited(bot / "submission_v2.py", SUBMISSION, pkg)}
    for f in ("fastfeat.py", "fastinputs.py", "fastpath.py"):
        new[f] = ((HERE.parent / f).read_text(encoding="utf-8").replace("allen_bot", pkg)
                  .replace("from bfu_sim import _sim_core", f"from {pkg} import _sim_core").replace("from bfu_sim._sim_core import", f"from {pkg}._sim_core import"))
    new["boost.py"] = (HERE / "boost.py").read_text(encoding="utf-8").replace("ALLEN_BOT_NUMPY", pkg.removesuffix("_bot").upper() + "_NUMPY").replace("allen_bot", pkg)
    lib = a.lib or build()
    shutil.copyfile(lib, bot / ("_sim_core.pyd" if sys.platform == "win32" else "_sim_core.so"))
    for f, text in new.items():
        (bot / f).write_text(text, encoding="utf-8", newline="\n")
    print(f"{bot}: done")


if __name__ == "__main__":
    main()
