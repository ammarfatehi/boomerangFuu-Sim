#!/usr/bin/env bash
# D178 (Allen): the net is told what happens next by a separate, finished net (seer.py). SE = recipe (FS) + --seer; its play is kept for the next one (--save-play).
# Controls: FS_s4 to s6 (field .682 .600 .616 = .633), same seeds, 20M. seq.sh [FILE]: waits until FILE is there. Rerun after a crash: finished runs are skipped.
set -u -o pipefail; cd "$(dirname "$0")/.."; mkdir -p out runs/xs nets; X=$HOME/src/bfu-train; SEER=${SEER:-$HOME/bfu-play/nets/seer_a.pt}
[ -n "${VIRTUAL_ENV:-}" ] || source $X/.venv/bin/activate
if [ -n "${1:-}" ]; then for _ in $(seq 1440); do [ -f "$1" ] && break; sleep 20; done; [ -f "$1" ] || { echo "gave up waiting for $1"; exit 1; }; fi
export ALLEN_MENU_OPEN=0
for s in ${SEEDS:-4 5 6}; do
  n=${NAME:-SE}_s$s
  [ -f runs/xs/$n/final.pt ] || WORKERS=${WORKERS:-6} ENVS=384 SKIP_EVAL=1 PREFLIGHT=warn ENT=0.003 ARENAS=rooms,maze,enclosed,square,temple,pinball \
   POOL="mickbot juker $X/runs/xs/ns_s2/final.pt $X/runs/xs/hot_s1/final.pt $X/runs/xs/mid_s1/final.pt $X/ckpt/d73.pt aimbot:1.0" POOLW="--pool-weights 2 2 0.5 0.5 0.5 2 2" \
   EXTRA="--seed 21$s --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --shaping-anneal 0.3 --lstm 128 --lstm-context 240 --foresee 0.05 --seer $SEER --save-play $HOME/bfu-play/train" nice -n 10 bash allen_bot/xs.sh $n "${STEPS:-20000000}" > out/$n.log 2>&1
  [ -f runs/xs/$n/final.pt ] || { echo "$(date +%H:%M) FAILED $n"; exit 1; }
  echo "$(date +%H:%M) RUN $n $(tail -1 runs/xs/$n/preflight.txt)"
  export PYTHONPATH=$PWD OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ALLEN_BIAS_DIR=1 ALLEN_RUST_BOTS=1 ALLEN_ARENAS=rooms,maze,enclosed,square,temple,pinball
  python -c "from allen_bot.submission_v2 import export; export('runs/xs/$n/final.pt','nets/$n.npz')"
  FLD=$HOME/bfu-field SEED0=9700000 python -m allen_bot.mickcheese 10 480 ammar,chiraag,self nets/$n.npz > out/score_$n.txt 2>&1; grep MEAN out/score_$n.txt || echo "FAILED score $n"
done
echo SEQDONE
