#!/usr/bin/env bash
# D186: the exam for checkpoints: ckexam.sh OUTDIR NAME=FILE.pt ...   (GAMES, PROCS, SEED0: 9700000 is the set every net was scored on, 9900000 the second one for close calls, D197). Done ones are skipped.
set -u -o pipefail; cd "$(dirname "$0")/.."; [ -n "${VIRTUAL_ENV:-}" ] || source $HOME/src/bfu-train/.venv/bin/activate
O=$1; shift; mkdir -p "$O"
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ALLEN_BIAS_DIR=1 ALLEN_RUST_BOTS=1 ALLEN_MENU_OPEN=0 ALLEN_ARENAS=rooms,maze,enclosed,square,temple,pinball
for x in "$@"; do n=${x%%=*}; f=${x#*=}
  grep -q MEAN "$O/$n.txt" 2>/dev/null && continue
  python -c "import sys; from allen_bot.submission_v2 import export; export(sys.argv[1], sys.argv[2])" "$f" "$O/$n.npz" > /dev/null
  FLD=$HOME/bfu-field SEED0=${SEED0:-9700000} nice -n 10 python -m allen_bot.mickcheese "${PROCS:-4}" "${GAMES:-480}" ammar,chiraag,self "$O/$n.npz" > "$O/$n.txt" 2>&1; echo "$n $(grep MEAN "$O/$n.txt" || echo FAILED)"
done; echo EXAMDONE
