#!/usr/bin/env bash
# D208, random pay: practice bots RR_<seed>, each with its own random pay (randpay.py) and random starts, 4.5M from one of our nets (by turns). The field is not in it.
# Half of the time against our nets, half against Mick, Juker and the aimbot: our nets stand off (rounds of 35 s, both armed, nobody throws), so against them alone a bot mostly waits.
#   SEEDS="1 4 7" rrq.sh OUR_NET.pt OUR_NET.pt [...]     STEPS SHARE
set -u -o pipefail; cd "$(dirname "$0")/.."; mkdir -p out/rr runs/xs; export ALLEN_MENU_OPEN=0; N=("$@"); P=""; W=""
for f in "$@"; do P="$P past:$f"; W="$W 1"; done; P="$P mickbot juker aimbot:1.0"; W="$W 1.3 1.3 1.3"
for s in ${SEEDS:?}; do n=RR_$s; mkdir runs/xs/$n.taken 2>/dev/null || continue
  export INIT=${N[$((s % ${#N[@]}))]}; O=$(PYTHONPATH=. python -m allen_bot.randpay $s) || exit 1; echo "$n from $INIT: $O" | tee out/rr/$n.pay
  IDEA=88 WORKERS=${WORKERS:-6} ENVS=384 NAV=0.1 SKIP_EVAL=1 PREFLIGHT=${PF:-warn} ENT=0.003 ARENAS=rooms,maze,enclosed,square,temple,pinball POOL="${P# }" POOLW="--pool-weights$W" \
   EXTRA="--seed 34$s --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --stick-lock --lstm 128 --lstm-context 240 --foresee 0.05 --wild-starts ${SHARE:-0.35} $O" nice -n 10 bash allen_bot/xs.sh $n "${STEPS:-4500000}" > out/rr/$n.log 2>&1
  echo "$(date +%H:%M) RRDONE $n $(ls runs/xs/$n/final.pt 2>&1) $(tail -1 runs/xs/$n/preflight.txt)"
done; echo RRALL
