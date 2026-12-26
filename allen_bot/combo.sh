#!/usr/bin/env bash
# D157: a practice bot that fights like Self-play A: paid for disc kills on a stunned enemy, trained against our own nets.
#   combo.sh NAME START.pt SEED TOTAL OUR_NET.pt [OUR_NET.pt ...]
set -u -o pipefail
NAME=$1; START=$2; SEED=$3; TOTAL=$4; shift 4
cd "$(dirname "$0")/.."; mkdir -p out runs/xs
P=""; W=""; for f in "$@"; do P="$P past:$f"; W="$W 1"; done
INIT=$START WORKERS=${WORKERS:-6} ENVS=${ENVS:-384} SKIP_EVAL=1 PREFLIGHT=${PREFLIGHT:-warn} ENT=0.003 ARENAS=rooms,maze,enclosed,square,temple,pinball ALLEN_MENU_OPEN=0 \
 POOL="${P# }" POOLW="--pool-weights$W" EXTRA="--seed $SEED --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --shaping-anneal 0.01 --bias combo=1.0 slash_kill=-0.5" \
 nice -n 10 bash allen_bot/xs.sh "$NAME" "$TOTAL"
echo "RUN $NAME rc=$? $(ls runs/xs/$NAME/final.pt 2>&1) $(tail -1 runs/xs/$NAME/preflight.txt)"
