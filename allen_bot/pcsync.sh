#!/usr/bin/env bash
# The PC's training folder (WSL ~/src/NAME) gets exactly the last commit, as macsync.sh does for the Mac.   bash allen_bot/pcsync.sh bfu-pc [sim]     (Windows, in the worktree)
#   sim   also builds the simulator there (needed the first time and when sim_core changed)
# Mick and Juker as on the Mac: mickbot.py and allen_mick.rs of 3570d78, or the pair would not be the same practice opponent (the newer pair, e7f9e90, is ported too but stronger).
# Train there with the Mac's numbers, the defaults of xs.sh differ on Linux: EPOCHS=2 CRITIC_EXTRA=0 MB=1024. Start jobs with ~/bin/bgjob, WSL shuts down when nothing runs.
case "$1" in bfu-sty2|bfu-gap|bfu-rec) echo "~/src/$1 holds changes made by hand that are not in git (AURORA session): never sync into it"; exit 1;; esac
# "sim" on a folder somebody has trained in is refused: on 2026-12-30 a "new" name was another session's folder, and its code was overwritten. SAME_FOLDER=1: yes, that one
if [ "${2:-}" = sim ] && [ "${SAME_FOLDER:-0}" != 1 ] && MSYS_NO_PATHCONV=1 wsl.exe -- bash -c "test -d ~/src/$1/runs"; then echo "~/src/$1 exists and has trainings in it: take another name (or SAME_FOLDER=1 if it is yours)"; exit 1; fi
set -eu; cd "$(dirname "$0")/.."; d=$1; T=$(cygpath -m "$(mktemp -d)")
[ -z "$(git status --porcelain -uno -- allen_bot sim_core)" ] || { echo "commit first:"; git status --short -uno -- allen_bot sim_core; exit 1; }
git -c core.autocrlf=false archive HEAD allen_bot bfu_sim data tournament training sim_core pyproject.toml > "$T/src.tar"
git show 3570d78:allen_bot/mickbot.py | tr -d '\r' > "$T/mickbot.py"; h() { git show $1:sim_core/src/allen_mick.rs | tr -d '\r' | grep -A1 '^const SOURCE_SHA256' | tail -1; }  # the ported rules are the same in both, only the checksum of mickbot.py differs
git show HEAD:sim_core/src/allen_mick.rs | tr -d '\r' | sed "s|^$(h HEAD)\$|$(h 3570d78)|" > "$T/allen_mick.rs"; git rev-parse --short HEAD | tr -d '\r' > "$T/COMMIT"
cat > "$T/in.sh" <<'I'
set -e; T=$1; D=~/src/$2; mkdir -p "$D"; cd "$D"; tar xf "$T/src.tar"; rm -f bfu_sim/*.pyd
find allen_bot bfu_sim tournament training sim_core \( -name '*.py' -o -name '*.sh' -o -name '*.rs' -o -name '*.toml' \) -exec sed -i 's/\r$//' {} +
cp "$T/mickbot.py" "$T/COMMIT" allen_bot/; cp "$T/allen_mick.rs" sim_core/src/
if [ "${3:-}" = sim ]; then W=$(mktemp -d); RUSTFLAGS="-C target-cpu=x86-64-v3" PATH=$HOME/.cargo/bin:$PATH ~/bfu-rustbots/.venv/bin/maturin build --release -i ~/.venvs/bfu/bin/python -o "$W" 2>&1 | grep -i "^error\|Built"
  python3 -c "import zipfile,glob,sys; z=zipfile.ZipFile(glob.glob(sys.argv[1]+'/*.whl')[0]); [open('bfu_sim/'+n.split('/')[-1],'wb').write(z.read(n)) for n in z.namelist() if n.endswith('.so')]" "$W"; fi
source ~/.venvs/bfu/bin/activate; PYTHONPATH=. python -W ignore -c "
from bfu_sim import _sim_core as s
from allen_bot import mick_pool as m
print('Rust Mick and Juker usable:', s.AllenMick.source_sha256() == m._source_sha256())
from allen_bot import fastnet, fastpath; print('fast paths:', fastpath.available(), 'fast nets:', fastnet.available())"
PYTHONPATH=. python -W ignore -m allen_bot.speedups note
echo "$2 = $(cat allen_bot/COMMIT)"; echo "start all runs at once, xs.sh takes turns with the other sessions (what runs and waits: python3 $D/allen_bot/trainq.py)"
I
W=/mnt/$(echo "$T" | sed 's/^\(.\):/\L\1/'); MSYS_NO_PATHCONV=1 wsl.exe -- bash "$W/in.sh" "$W" "$d" "${2:-}" | tr -d '\0'
