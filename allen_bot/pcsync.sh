#!/usr/bin/env bash
# `bfu start` calls this; by hand only for a folder to test in (TOOLS.md). The PC's training folder (WSL ~/src/NAME) gets exactly the last commit, as macsync.sh does for the Mac.   bash allen_bot/pcsync.sh bfu-pc [sim]     (Windows, in the worktree)
#   sim   also puts the simulator of this commit there (needed the first time and when sim_core changed). Builds are kept in ~/src/.bfu-sims by the sum of their source, as on the Mac: only the first folder waits for one
# Mick and Juker as on the Mac: mickbot.py and allen_mick.rs of 3570d78, or the pair would not be the same practice opponent (the newer pair, e7f9e90, is ported too but stronger).
# Train there with the Mac's numbers, the defaults of xs.sh differ on Linux: EPOCHS=2 CRITIC_EXTRA=0 MB=1024. Start jobs with ~/bin/bgjob, WSL shuts down when nothing runs.
case "$1" in bfu-sty2|bfu-gap|bfu-rec) echo "~/src/$1 holds changes made by hand that are not in git (AURORA session): never sync into it"; exit 1;; esac
# "sim" on a folder somebody has trained in is refused: on 2026-12-30 a "new" name was another session's folder, and its code was overwritten. SAME_FOLDER=1: yes, that one
if [ "${2:-}" = sim ] && [ "${SAME_FOLDER:-0}" != 1 ] && MSYS_NO_PATHCONV=1 wsl.exe -- bash -c "test -d ~/src/$1/runs"; then echo "~/src/$1 exists and has trainings in it: take another name (or SAME_FOLDER=1 if it is yours)"; exit 1; fi
set -eu; cd "$(dirname "$0")/.."; d=$1; T=$(cygpath -m "$(mktemp -d)")
AT=${AT:-HEAD}  # bfu_speedup.py: another commit than the last
[ $AT != HEAD ] || [ -z "$(git status --porcelain -uno -- allen_bot sim_core)" ] || { echo "commit first:"; git status --short -uno -- allen_bot sim_core; exit 1; }
git -c core.autocrlf=false archive $AT allen_bot bfu_sim data tournament training sim_core pyproject.toml > "$T/src.tar"
git show 3570d78:allen_bot/mickbot.py | tr -d '\r' > "$T/mickbot.py"; h() { git show $1:sim_core/src/allen_mick.rs | tr -d '\r' | grep -A1 '^const SOURCE_SHA256' | tail -1; }  # the ported rules are the same in both, only the checksum of mickbot.py differs
git show $AT:sim_core/src/allen_mick.rs | tr -d '\r' | sed "s|^$(h $AT)\$|$(h 3570d78)|" > "$T/allen_mick.rs"; git rev-parse --short $AT | tr -d '\r' > "$T/COMMIT"
cat > "$T/in.sh" <<'I'
set -e; T=$1; D=~/src/$2; mkdir -p "$D"; cd "$D"; tar xf "$T/src.tar"; rm -f bfu_sim/*.pyd
find allen_bot bfu_sim tournament training sim_core \( -name '*.py' -o -name '*.sh' -o -name '*.rs' -o -name '*.toml' \) -exec sed -i 's/\r$//' {} +
cp "$T/mickbot.py" "$T/COMMIT" allen_bot/; cp "$T/allen_mick.rs" sim_core/src/
if [ "${3:-}" = sim ]; then R="-C target-cpu=x86-64-v3"
  S=$( { find sim_core pyproject.toml -path sim_core/target -prune -o -type f \( -name '*.rs' -o -name '*.toml' -o -name '*.lock' \) -print | LC_ALL=C sort | xargs sha1sum; echo "$R"; ~/.venvs/bfu/bin/python -V; } | sha1sum | cut -c1-16); K=~/src/.bfu-sims/$S
  if [ ! -d "$K" ]; then echo "building the simulator of this commit ($S)"; W=$(mktemp -d)
    CARGO_TARGET_DIR=~/src/.bfu-sims/target RUSTFLAGS="$R" PATH=$HOME/.cargo/bin:$PATH nice -n 5 ~/bfu-rustbots/.venv/bin/maturin build --release -i ~/.venvs/bfu/bin/python -o "$W" > "$W/log" 2>&1 || { grep "^error" -A6 "$W/log" | head -30; echo "THE SIMULATOR DID NOT BUILD, see $W/log"; exit 1; }
    python3 -c "import zipfile,glob,sys; z=zipfile.ZipFile(glob.glob(sys.argv[1]+'/*.whl')[0]); [open(sys.argv[1]+'/'+n.split('/')[-1],'wb').write(z.read(n)) for n in z.namelist() if n.endswith('.so')]" "$W"
    mkdir "$K.$$"; cp "$W"/_sim_core*.so "$K.$$/"; mv "$K.$$" "$K" 2>/dev/null || rm -rf "$K.$$"; fi
  for f in "$K"/_sim_core*.so; do cp "$f" bfu_sim/.next.$$; mv bfu_sim/.next.$$ "bfu_sim/$(basename "$f")"; done; fi
source ~/.venvs/bfu/bin/activate; PYTHONPATH=. python -W ignore -c "
from bfu_sim import _sim_core as s
from allen_bot import mick_pool as m
print('Rust Mick and Juker usable:', s.AllenMick.source_sha256() == m._source_sha256())
from allen_bot import fastnet, fastpath; print('fast paths:', fastpath.available(), 'fast nets:', fastnet.available())"
[ "${4:-1}" = 0 ] || PYTHONPATH=. python -W ignore -m allen_bot.speedups note
echo "$2 = $(cat allen_bot/COMMIT)"; echo "trainings are started with: bfu start PLAN.toml (TOOLS.md); what runs: bfu status"
I
W=/mnt/$(echo "$T" | sed 's/^\(.\):/\L\1/'); MSYS_NO_PATHCONV=1 wsl.exe -- bash "$W/in.sh" "$W" "$d" "${2:-}" "${NOTE:-1}" | tr -d '\0'
