#!/usr/bin/env bash
# D210, a sweep of exploiters with random pay (Allen's design): every bot starts from our best net and plays only against the frozen copy of it; its random pay (randpay.py) fades to nothing by 70% of
# the run, after that only kills and deaths count. 2M each, earlystop.py ends the hopeless ones; a bot that pays for its dashes gets up to 6M, for it falls before it climbs. Then rwscore.py.
#   SEEDS="7 2 4 6" rwq.sh BEST.pt     (several of these at once share one list: every seed is taken once)
set -u -o pipefail; cd "$(dirname "$0")/.."; mkdir -p out/rw runs/xs; export ALLEN_MENU_OPEN=0 INIT=${1:?}
for s in ${SEEDS:?}; do n=RW_$s; mkdir runs/xs/$n.taken 2>/dev/null || continue
  O=$(PYTHONPATH=. python -m allen_bot.randpay $s) || exit 1; case "$O" in *" dash=-"*) kind=long; steps=6000000; share=0.35;; *) kind=normal; steps=2000000; share=0.8;; esac
  echo "$n $kind $(PYTHONPATH=. python -c "from allen_bot.randpay import temper; print(temper($s))"): $O" | tee out/rw/$n.pay
  PYTHONPATH=. python -m allen_bot.earlystop runs/xs/$n $kind > out/rw/$n.stop 2>&1 &
  IDEA=94 WORKERS=${WORKERS:-6} ENVS=384 NAV=0.1 SKIP_EVAL=1 PREFLIGHT=${PF:-warn} ENT=0.003 EPOCHS=2 CRITIC_EXTRA=0 MB=1024 ARENAS=rooms,maze,enclosed,square,temple,pinball POOL="past:$INIT" POOLW="--pool-weights 1" \
   EXTRA="--seed 35$s --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --stick-lock --lstm 128 --lstm-context 240 --foresee 0.05 --wild-starts $share --shaping-anneal 0.7 --shaping-floor 0 $O" nice -n 10 bash allen_bot/xs.sh $n $steps > out/rw/$n.log 2>&1
  echo "$(date +%H:%M) RWDONE $n $(ls runs/xs/$n/final.pt 2>/dev/null) $(cat runs/xs/$n/STOPPED.txt 2>/dev/null)"
done; echo RWALL
