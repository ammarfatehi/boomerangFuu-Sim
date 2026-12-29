#!/usr/bin/env bash
# D210, exploiters with random pay (Allen's design): every bot starts from our best net and plays only against the frozen copy of it; its random pay (randpay.py) fades to nothing by 70% of the run,
# after that only kills and deaths count. Then playstyle.py: who beats the frozen net (55% or more) and plays differently (5 or more)?     SEEDS="1 3 2" rwq.sh BEST.pt      STEPS SHARE
set -u -o pipefail; cd "$(dirname "$0")/.."; mkdir -p out/rw runs/xs; export ALLEN_MENU_OPEN=0 INIT=${1:?}
for s in ${SEEDS:?}; do n=RW_$s; mkdir runs/xs/$n.taken 2>/dev/null || continue
  O=$(PYTHONPATH=. python -m allen_bot.randpay $s) || exit 1; echo "$n $(PYTHONPATH=. python -c "from allen_bot.randpay import temper; print(temper($s))"): $O" | tee out/rw/$n.pay
  IDEA=93 WORKERS=${WORKERS:-6} ENVS=384 NAV=0.1 SKIP_EVAL=1 PREFLIGHT=${PF:-warn} ENT=0.003 EPOCHS=2 CRITIC_EXTRA=0 MB=1024 ARENAS=rooms,maze,enclosed,square,temple,pinball POOL="past:$INIT" POOLW="--pool-weights 1" \
   EXTRA="--seed 35$s --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --stick-lock --lstm 128 --lstm-context 240 --foresee 0.05 --wild-starts ${SHARE:-0.35} --shaping-anneal 0.7 --shaping-floor 0 $O" nice -n 10 bash allen_bot/xs.sh $n "${STEPS:-6000000}" > out/rw/$n.log 2>&1
  echo "$(date +%H:%M) RWDONE $n $(ls runs/xs/$n/final.pt 2>&1) $(tail -1 runs/xs/$n/preflight.txt)"
done; echo RWALL
