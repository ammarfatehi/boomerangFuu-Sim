#!/usr/bin/env bash
# D186: the recipe (FS) + --rewind, same seeds and schedule, so FS_s1 to s6 and their checkpoints are the control. SEEDS, STEPS, EVERY, TAG.
set -u -o pipefail; cd "$(dirname "$0")/.."; mkdir -p out runs/xs nets; X=$HOME/src/bfu-train
[ -n "${VIRTUAL_ENV:-}" ] || source $X/.venv/bin/activate
export ALLEN_MENU_OPEN=0 BFU_SERIAL=1
for s in ${SEEDS:-4 5 6}; do
  n=${TAG:-}RW_s$s
  [ -f runs/xs/$n/final.pt ] || IDEA=63 WORKERS=${WORKERS:-6} ENVS=384 NAV=0.1 SKIP_EVAL=1 PREFLIGHT=${PF:-stop} ENT=0.003 ARENAS=rooms,maze,enclosed,square,temple,pinball \
   POOL="mickbot juker $X/runs/xs/ns_s2/final.pt $X/runs/xs/hot_s1/final.pt $X/runs/xs/mid_s1/final.pt $X/ckpt/d73.pt aimbot:1.0" POOLW="--pool-weights 2 2 0.5 0.5 0.5 2 2" \
   EXTRA="--seed 21$s --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --shaping-anneal 0.3 --lstm 128 --lstm-context 240 --foresee 0.05 --rewind ${EVERY:-16} --stop-at ${STOP:-5000000} ${MORE:-}" nice -n 10 bash allen_bot/xs.sh $n "${STEPS:-20000000}" > out/$n.log 2>&1
  [ -f runs/xs/$n/final.pt ] || { echo "$(date +%H:%M) FAILED $n: $(cat runs/xs/$n/STOPPED.txt 2>/dev/null)"; continue; }
  echo "$(date +%H:%M) RUN $n $(tail -1 runs/xs/$n/preflight.txt)"
done
echo RWQDONE
