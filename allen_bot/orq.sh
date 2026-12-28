#!/usr/bin/env bash
# D185: the auto router as its own net, short try-outs. ORA no memory, ORB with memory, ORC inside the main net (as D177). KINDS, STEPS, SEED, TAG.
set -u -o pipefail; cd "$(dirname "$0")/.."; mkdir -p out runs/xs nets; X=$HOME/src/bfu-train; SEER=${SEER:-$HOME/bfu-play/nets/seer_a.pt}
[ -n "${VIRTUAL_ENV:-}" ] || source $X/.venv/bin/activate
export ALLEN_MENU_OPEN=0; s=${SEED:-4}
for k in ${KINDS:-ORA ORB ORC}; do
  n=${TAG:-}${k}_s$s; case $k in ORA) MORE="--own-router";; ORB) MORE="--own-router --router-lstm 64";; *) MORE="";; esac
  [ -f runs/xs/$n/final.pt ] || IDEA=1 WORKERS=${WORKERS:-6} ENVS=384 NAV=0 SKIP_EVAL=1 PREFLIGHT=${PF:-stop} ENT=0.003 ARENAS=rooms,maze,enclosed,square,temple,pinball \
   POOL="mickbot juker $X/runs/xs/ns_s2/final.pt $X/runs/xs/hot_s1/final.pt $X/runs/xs/mid_s1/final.pt $X/ckpt/d73.pt aimbot:1.0" POOLW="--pool-weights 2 2 0.5 0.5 0.5 2 2" \
   EXTRA="--seed 21$s --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --shaping-anneal 0.3 --lstm 128 --lstm-context 240 --foresee 0.05 --stick-lock --seer $SEER --goals $MORE" nice -n 10 bash allen_bot/xs.sh $n "${STEPS:-3000000}" > out/$n.log 2>&1
  [ -f runs/xs/$n/final.pt ] || { echo "$(date +%H:%M) FAILED $n: $(cat runs/xs/$n/STOPPED.txt 2>/dev/null)"; continue; }
  echo "$(date +%H:%M) RUN $n $(tail -1 runs/xs/$n/preflight.txt)"
  [ -n "${NOUSE:-}" ] || PYTHONPATH=$PWD OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ALLEN_BIAS_DIR=1 ALLEN_RUST_BOTS=1 ALLEN_ARENAS=rooms,maze,enclosed,square,temple,pinball \
     python -m allen_bot.goaluse runs/xs/$n/final.pt "${ROUNDS:-600}" mickbot juker 2>&1 | grep -v -i warn | tee out/use_$n.txt
done
echo ORQDONE
