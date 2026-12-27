#!/usr/bin/env bash
# D175 + D176, one after the other so both show a first result early. Controls for both: FS_s4 to s6 (field .682 .600 .616 = .633), same recipe, seeds, 20M.
#   DI = recipe + --dash-ahead (where each dash would end). BG = recipe with a net 8.5 times as large (trunk 3 x 1024 with normalisation, memory 512).
# bigq.sh [LOG WORD]: waits until WORD is in LOG. Rerun after a crash: finished runs are skipped. A failed run does not stop the others.
set -u -o pipefail; cd "$(dirname "$0")/.."; mkdir -p out runs/xs nets; X=$HOME/src/bfu-train
[ -n "${VIRTUAL_ENV:-}" ] || source $X/.venv/bin/activate
if [ -n "${1:-}" ]; then for _ in $(seq 2160); do grep -q "$2" "$1" && break; sleep 20; done; grep -q "$2" "$1" || { echo "gave up waiting for $2"; exit 1; }; fi
for s in 4 5 6; do for k in DI BG; do
  n=${k}_s$s; [ "$k" = DI ] && MORE="--dash-ahead --lstm 128" || MORE="--arch 1024 128 256 3 --trunk-norm --lstm 512"
  [ -f runs/xs/$n/final.pt ] || WORKERS=6 ENVS=384 SKIP_EVAL=1 PREFLIGHT=warn ENT=0.003 ARENAS=rooms,maze,enclosed,square,temple,pinball ALLEN_MENU_OPEN=0 \
   POOL="mickbot juker $X/runs/xs/ns_s2/final.pt $X/runs/xs/hot_s1/final.pt $X/runs/xs/mid_s1/final.pt $X/ckpt/d73.pt aimbot:1.0" POOLW="--pool-weights 2 2 0.5 0.5 0.5 2 2" \
   EXTRA="--seed 21$s --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --shaping-anneal 0.3 --lstm-context 240 --foresee 0.05 $MORE" nice -n 10 bash allen_bot/xs.sh $n "${STEPS:-20000000}" > out/$n.log 2>&1
  [ -f runs/xs/$n/final.pt ] || { echo "$(date +%H:%M) FAILED $n"; continue; }
  echo "$(date +%H:%M) RUN $n $(tail -1 runs/xs/$n/preflight.txt)"
  python -c "from allen_bot.submission_v2 import export; export('runs/xs/$n/final.pt','nets/$n.npz')"
  FLD=$HOME/bfu-field PYTHONPATH=$PWD OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ALLEN_BIAS_DIR=1 ALLEN_RUST_BOTS=1 \
   ALLEN_ARENAS=rooms,maze,enclosed,square,temple,pinball SEED0=9700000 python -m allen_bot.mickcheese 10 480 ammar,chiraag,self nets/$n.npz > out/score_$n.txt 2>&1
  grep MEAN out/score_$n.txt
done; done
echo BIGQDONE
