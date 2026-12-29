#!/usr/bin/env bash
# D205: a practice bot that punishes our dash (IDEAS rows 78, 82). CB of D157 (combo.sh: paid 1 more for a disc kill on a stunned enemy, .5 less for a slash kill) on today's recipe, 4.5M more against our own nets.
#   KIND=PA goes on from an --aim-lock net (it can aim after a dash), KIND=PK from the same recipe without it.   pnq.sh START.pt OUR_NET.pt [OUR_NET.pt ...]     KIND SEED STEPS
set -u -o pipefail; cd "$(dirname "$0")/.."; mkdir -p out runs/xs; k=${KIND:?PA or PK}; s=${SEED:-5}; n=${TAG:-}${k}_s$s; export INIT=$1 ALLEN_MENU_OPEN=0; shift
P=""; W=""; for f in "$@"; do P="$P past:$f"; W="$W 1"; done; M=""; [ $k = PA ] && M="--aim-lock"
IDEA=78 WORKERS=${WORKERS:-6} ENVS=384 NAV=0 SKIP_EVAL=1 PREFLIGHT=${PF:-warn} ENT=0.003 ARENAS=rooms,maze,enclosed,square,temple,pinball POOL="${P# }" POOLW="--pool-weights$W" \
 EXTRA="--seed 32$s --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --stick-lock --lstm 128 --lstm-context 240 --foresee 0.05 --bias combo=1.0 slash_kill=-0.5 $M" nice -n 10 bash allen_bot/xs.sh $n "${STEPS:-4500000}" > out/$n.log 2>&1
echo "$(date +%H:%M) PNDONE $n $(ls runs/xs/$n/final.pt 2>&1) $(tail -1 runs/xs/$n/preflight.txt)"
