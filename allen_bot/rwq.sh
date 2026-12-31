#!/usr/bin/env bash
# D210, a sweep of exploiters with random pay (Allen's design): every bot starts from our best net and plays only against the frozen copy of it; its random pay (randpay.py) fades to nothing by 70% of
# the run, after that only kills and deaths count. 2M each, earlystop.py ends the hopeless ones; a bot that pays for its dashes gets up to 6M, for it falls before it climbs. Then rwscore.py.
# D221: who still climbs at the end goes on for LEG more steps (3M) as RW_nb, in its own circumstances, paid for kills and deaths only.
#   SEEDS="7 2 4 6" rwq.sh BEST.pt     (several of these at once share one list: every seed is taken once)
set -u -o pipefail; cd "$(dirname "$0")/.."; mkdir -p out/rw runs/xs; export ALLEN_BY_HAND=1 ALLEN_MENU_OPEN=0 INIT=${1:?}
for s in ${SEEDS:?}; do n=RW_$s; mkdir runs/xs/$n.taken 2>/dev/null || continue
  V=$(PYTHONPATH=. python -m allen_bot.randpay shell $s $INIT) || exit 1; eval "$V"; steps=${TRY:-$steps}  # TRY: a short try. O the pay, T its kind, and from seed 56 on (D216) its own MAPS, WHEN = how its rounds begin, ENEMY
  echo "$n $kind $T, maps $MAPS, start ${WHEN:-as usual}, against $ENEMY: $O" | tee out/rw/$n.pay
  leg() { # NAME KIND STEPS FROM "THE PAY"
  PYTHONPATH=. python -m allen_bot.earlystop runs/xs/$1 $2 $GOOD > out/rw/$1.stop 2>&1 &
  IDEA=94 INIT=$4 WORKERS=${WORKERS:-6} ENVS=384 NAV=0.1 SKIP_EVAL=1 PREFLIGHT=${PF:-warn} ENT=0.003 EPOCHS=2 CRITIC_EXTRA=0 MB=1024 ARENAS=$MAPS POOL="$ENEMY" POOLW="--pool-weights $WEIGHTS" \
   EXTRA="--seed 35$s --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --stick-lock --lstm 128 --lstm-context 240 --foresee 0.05 --wild-starts $share ${WHEN:+--wild-when $WHEN} --shaping-anneal 0.7 --shaping-floor 0 $5" nice -n 10 bash allen_bot/xs.sh $1 $3 > out/rw/$1.log 2>&1
  echo "$(date +%H:%M) RWDONE $1 $(ls runs/xs/$1/final.pt 2>/dev/null) $(cat runs/xs/$1/STOPPED.txt 2>/dev/null)"; }
  leg $n $kind $steps $INIT "$O"
  PYTHONPATH=. python -m allen_bot.earlystop runs/xs/$n rising && leg ${n}b long ${LEG:-3000000} runs/xs/$n/final.pt ""  # "": the usual pay of xs.sh
done; echo RWALL
