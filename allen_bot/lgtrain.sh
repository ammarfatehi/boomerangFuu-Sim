#!/usr/bin/env bash
# D156: our own recipe (KC, D151) with a league as its opponents.  lgtrain.sh NAME SEED TOTAL LEAGUE_DIR [ACTIVE=8]   (MIX=1: half the time today's pool; INIT=net.pt BIAS="k=v .." ANNEAL=.01: a practice bot that goes on from a net)
# Every saved version in LEAGUE_DIR has the same share of the time; each worker plays ACTIVE of them at once, others every 400 rounds.
set -u -o pipefail
NAME=$1; SEED=$2; TOTAL=$3; L=$4; ACTIVE=${5:-8}
cd "$(dirname "$0")/.."; mkdir -p out runs/xs
P=""; W=""; for f in "$L"/*/gen_*.pt; do P="$P past:$f"; W="$W 1"; done
[ -n "$P" ] || { echo "no nets in $L"; exit 1; }
if [ "${MIX:-0}" = 1 ]; then  # half the time today's pool (KC, D151). 8 of 87 play at once: with these weights today's seven get .50 of the places (simulated)
  X=$HOME/src/bfu-train; c=$(python -c "print(0.175 * $(echo $W | wc -w))")
  P="$P mickbot juker $X/runs/xs/ns_s2/final.pt $X/runs/xs/hot_s1/final.pt $X/runs/xs/mid_s1/final.pt $X/ckpt/d73.pt aimbot:1.0"
  for w in 2 2 .5 .5 .5 2 2; do W="$W $(python -c "print($w * $c)")"; done
fi
WORKERS=${WORKERS:-6} ENVS=${ENVS:-384} SKIP_EVAL=1 PREFLIGHT=${PREFLIGHT:-warn} ENT=0.003 ARENAS=rooms,maze,enclosed,square,temple,pinball ALLEN_MENU_OPEN=0 \
 POOL="${P# }" POOLW="--pool-weights$W" EXTRA="--seed $SEED --pool-by-time --pool-active $ACTIVE --recall-feats --menu --rel-inputs --true-inputs --shaping-anneal ${ANNEAL:-0.3} ${BIAS:+--bias $BIAS}" \
 nice -n 10 bash allen_bot/xs.sh "$NAME" "$TOTAL"
echo "RUN $NAME rc=$? $(ls runs/xs/$NAME/final.pt 2>&1) $(tail -1 runs/xs/$NAME/preflight.txt)"
