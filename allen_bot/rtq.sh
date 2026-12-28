#!/usr/bin/env bash
# D195: does a net that learns under the taught auto router get better? 3M each, same seeds and code. Exam + practice of the last checkpoint.
#   RC  as RT with the credit for walking put right (goals.walk_advantage: average, not sum)
#   RF  as RC, but the pay for walking there fades like the recipe's own (--goal-pay-fade)
#   PL  the recipe as it is (pay for closing in on the enemy)     OC  places by a head of its own (as r2ORC)     RT  places by the taught router ($ROUTER), fixed
set -u -o pipefail; cd "$(dirname "$0")/.."; mkdir -p out runs/xs; X=$HOME/src/bfu-train; SEER=${SEER:-$HOME/bfu-play/nets/seer_a.pt}; ROUTER=${ROUTER:-$HOME/src/bfu-rp/out/pf/own_1.pt}
[ -n "${VIRTUAL_ENV:-}" ] || source $X/.venv/bin/activate
export ALLEN_MENU_OPEN=0; A=$HOME/src/bfu-aux/runs/xs
for s in ${SEEDS_:-4 5}; do for k in ${KINDS:-RT PL OC}; do
  n=${TAG:-}${k}_s$s; mkdir runs/$n.taken 2>/dev/null || continue
  case $k in PL) NAV_=0.1; MORE="";; OC) NAV_=0; MORE="--goals";; RF) NAV_=0; MORE="--goals --own-router --router-from $ROUTER --goal-pay-fade";; *) NAV_=0; MORE="--goals --own-router --router-from $ROUTER";; esac
  WORKERS=${WORKERS:-6} ENVS=384 NAV=$NAV_ SKIP_EVAL=1 PREFLIGHT=${PF:-stop} ENT=0.003 ARENAS=rooms,maze,enclosed,square,temple,pinball \
   POOL="mickbot juker $X/runs/xs/ns_s2/final.pt $X/runs/xs/hot_s1/final.pt $X/runs/xs/mid_s1/final.pt $X/ckpt/d73.pt aimbot:1.0" POOLW="--pool-weights 2 2 0.5 0.5 0.5 2 2" \
   EXTRA="--seed 21$s --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --shaping-anneal 0.3 --lstm 128 --lstm-context 240 --foresee 0.05 --stick-lock --seer $SEER $MORE" nice -n 10 bash allen_bot/xs.sh $n "${STEPS:-3000000}" > out/$n.log 2>&1
  [ -f runs/xs/$n/final.pt ] || { echo "$(date +%H:%M) FAILED $n: $(cat runs/xs/$n/STOPPED.txt 2>/dev/null)"; continue; }
  echo "$(date +%H:%M) RUN $n $(tail -1 runs/xs/$n/preflight.txt | cut -c1-120)"; [ -z "${NOPLAY:-}" ] || continue
  export PYTHONPATH=$PWD FLD=$HOME/bfu-field ALLEN_ARENAS=rooms,maze,enclosed,square,temple,pinball ALLEN_BIAS_DIR=1 ALLEN_RUST_BOTS=1
  for o in "exam rival:ammar,rival:chiraag,rival:ian" "practice mickbot,juker,past:$A/KC_s6/final.pt,past:$A/FS_s5/final.pt"; do set -- $o
    SEEDS=91,92 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 nice -n 10 python -m allen_bot.routerplay 6 1280 runs/xs/$n/final.pt $2 own 2>&1 | grep "mean\|Error" | sed "s/^/$n $1 /"; done
done; done; echo RTQDONE
