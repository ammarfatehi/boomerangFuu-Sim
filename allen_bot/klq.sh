#!/usr/bin/env bash
# D160: the plain recipe (KC) with half the step size (target KL .005), seeds 214 to 216, after the log $1 says CFDONE; controls = KC_s4 to s6 of confirmq.sh. Rerun after a crash: finished runs are skipped.
cd "$(dirname "$0")/.."; source ~/src/bfu-train/.venv/bin/activate; mkdir -p out nets
until grep -qE "CFDONE|FAILED" "$1"; do sleep 20; done
for s in 4 5 6; do
  n=KL_s$s
  [ -f runs/xs/$n/final.pt ] || KL=0.005 bash allen_bot/lstmtrain.sh $n 21$s 20000000 "--shaping-anneal 0.3" > out/$n.log 2>&1
  [ -f runs/xs/$n/final.pt ] || { echo "FAILED $n"; exit 1; }
  echo "$(date +%H:%M) $(tail -1 out/$n.log)"
  python -c "from allen_bot.submission_v2 import export; export('runs/xs/$n/final.pt','nets/$n.npz')"
  FLD=$HOME/bfu-field PYTHONPATH=$PWD OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ALLEN_BIAS_DIR=1 ALLEN_RUST_BOTS=1 \
   ALLEN_ARENAS=rooms,maze,enclosed,square,temple,pinball SEED0=9700000 python -m allen_bot.mickcheese 10 480 ammar,chiraag,self nets/$n.npz > out/score_$n.txt 2>&1
  grep MEAN out/score_$n.txt
done
echo KLDONE
