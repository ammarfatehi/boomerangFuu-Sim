#!/usr/bin/env bash
# D208, random starts: a finished 20M net goes on for 4.5M, SHARE of the rounds beginning with random play. The control is PC_s<SEED> of D206 (puq.sh): same start, seed and recipe without them.
#   SEED=5 wsq.sh START.pt     SHARE STEPS TAG
set -u -o pipefail; cd "$(dirname "$0")/.."; mkdir -p out/ws runs/xs nets/avg; X=$HOME/src/bfu-train; s=${SEED:?}; export INIT=$1 ALLEN_MENU_OPEN=0; n=${TAG:-WS}_s$s
mkdir runs/xs/$n.taken 2>/dev/null || { echo "$n is taken"; exit 0; }
IDEA=87 WORKERS=${WORKERS:-6} ENVS=384 NAV=0 SKIP_EVAL=1 PREFLIGHT=${PF:-warn} ENT=0.003 ARENAS=rooms,maze,enclosed,square,temple,pinball \
 POOL="mickbot juker $X/runs/xs/ns_s2/final.pt $X/runs/xs/hot_s1/final.pt $X/runs/xs/mid_s1/final.pt $X/ckpt/d73.pt aimbot:1.0" POOLW="--pool-weights 2 2 0.5 0.5 0.5 2 2" \
 EXTRA="--seed 33$s --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --stick-lock --lstm 128 --lstm-context 240 --foresee 0.05 --wild-starts ${SHARE:-0.35}" nice -n 10 bash allen_bot/xs.sh $n "${STEPS:-4500000}" > out/ws/$n.log 2>&1
[ -f runs/xs/$n/final.pt ] || { echo "$(date +%H:%M) FAILED $n $(cat runs/xs/$n/STOPPED.txt 2>/dev/null) $(grep FAIL out/ws/$n.log | head -2)"; exit 1; }
echo "$(date +%H:%M) RUN $n $(tail -1 runs/xs/$n/preflight.txt)"
python -m allen_bot.avgnet nets/avg/$n.pt runs/xs/$n/ckpt_3M.pt runs/xs/$n/ckpt_4M.pt runs/xs/$n/final.pt > /dev/null
GAMES=960 bash allen_bot/ckexam.sh out/ws $n=nets/avg/$n.pt
