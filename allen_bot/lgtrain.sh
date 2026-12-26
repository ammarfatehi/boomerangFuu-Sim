#!/usr/bin/env bash
# D156: our own recipe (KC, D151) with a league as its opponents.  lgtrain.sh NAME SEED TOTAL LEAGUE_DIR [ACTIVE=8]
# Every saved version in LEAGUE_DIR has the same share of the time; each worker plays ACTIVE of them at once, others every 400 rounds.
set -u -o pipefail
NAME=$1; SEED=$2; TOTAL=$3; L=$4; ACTIVE=${5:-8}
cd "$(dirname "$0")/.."; mkdir -p out runs/xs
P=""; W=""; for f in "$L"/*/gen_*.pt; do P="$P past:$f"; W="$W 1"; done
[ -n "$P" ] || { echo "no nets in $L"; exit 1; }
WORKERS=${WORKERS:-6} ENVS=${ENVS:-384} SKIP_EVAL=1 PREFLIGHT=${PREFLIGHT:-warn} ENT=0.003 ARENAS=rooms,maze,enclosed,square,temple,pinball ALLEN_MENU_OPEN=0 \
 POOL="${P# }" POOLW="--pool-weights$W" EXTRA="--seed $SEED --pool-by-time --pool-active $ACTIVE --recall-feats --menu --rel-inputs --true-inputs --shaping-anneal ${ANNEAL:-0.3}" \
 nice -n 10 bash allen_bot/xs.sh "$NAME" "$TOTAL"
echo "RUN $NAME rc=$? $(ls runs/xs/$NAME/final.pt 2>&1) $(tail -1 runs/xs/$NAME/preflight.txt)"
