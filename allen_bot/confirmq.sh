#!/usr/bin/env bash
# D159, second round: prediction training (FS) against the plain recipe (KC) on three fresh seeds, one after the other, after the log $1 says RODONE. Rerun after a crash: finished runs are skipped.
cd "$(dirname "$0")/.."; source ~/src/bfu-train/.venv/bin/activate; mkdir -p out nets
until grep -qE "RODONE" "$1"; do sleep 20; done
for s in 4 5 6; do for r in FS KC; do
  n=${r}_s$s; x="--shaping-anneal 0.3"; [ $r = FS ] && x="$x --lstm 128 --lstm-context 240 --foresee 0.05"
  [ -f runs/xs/$n/final.pt ] || bash allen_bot/lstmtrain.sh $n 21$s 20000000 "$x" > out/$n.log 2>&1
  [ -f runs/xs/$n/final.pt ] || { echo "FAILED $n"; exit 1; }
  echo "$(date +%H:%M) $(tail -1 out/$n.log)"
  python -c "from allen_bot.submission_v2 import export; export('runs/xs/$n/final.pt','nets/$n.npz')"
  FLD=$HOME/bfu-field PYTHONPATH=$PWD OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ALLEN_BIAS_DIR=1 ALLEN_RUST_BOTS=1 \
   ALLEN_ARENAS=rooms,maze,enclosed,square,temple,pinball SEED0=9700000 python -m allen_bot.mickcheese 10 480 ammar,chiraag,self nets/$n.npz > out/score_$n.txt 2>&1
  grep MEAN out/score_$n.txt
done; done
echo CFDONE
