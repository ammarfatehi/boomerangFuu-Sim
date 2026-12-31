#!/usr/bin/env bash
# D213, the loop (leagueloop.py): bots that beat our net join the league, our net trains against the whole league, a new sweep of random pay (rwq.sh) looks for bots that beat the new one, and so on.
#   loop.sh FIRST LAST      ROUND 1 takes the sweep that is there (runs/xs/RW_*) and MORE="NAME=NET.pt ..."; every later one makes its own 30 bots, three at a time.
# STEPS of our net per round (8M), PROCS for the matches, OUTSIDE = bots that stay out of the league, for the check. A round in which nobody joins ends the loop.
set -u -o pipefail; cd "$(dirname "$0")/.."; mkdir -p out/loop runs/xs nets/avg; export ALLEN_BY_HAND=1 PYTHONPATH=$PWD ALLEN_MENU_OPEN=0 PROCS=${PROCS:-8}
ENVV="ALLEN_ARENAS=rooms,maze,enclosed,square,temple,pinball ALLEN_BIAS_DIR=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ALLEN_RUST_BOTS=1"
LL="env $ENVV nice -n 5 python -W ignore -m allen_bot.leagueloop"
finished() { # NAME=NET.pt of the bots with these seeds that ended by themselves or were stopped as good
  for s in $1; do d=runs/xs/RW_$s; [ -f ${d}b/final.pt ] || grep -q ^GOOD ${d}b/STOPPED.txt 2>/dev/null && d=${d}b; f=$d/final.pt  # b: the second leg (D221)
    [ -f $f ] || { grep -q ^GOOD $d/STOPPED.txt 2>/dev/null && f=$(ls $d/ckpt_*M.pt | sort -t_ -k3 -V | tail -1) || continue; }; echo "RW_$s=$f"; done; }
for r in $(seq $1 $2); do a=$((26 + 30 * (r - 1))); seeds=$(seq -s ' ' $a $((a + 29)) | sed 's/ $//'); MAIN=$($LL main) || exit 1; echo "$(date +%H:%M) ROUND $r against $MAIN"
  if [ $r -gt 1 ]; then for k in 1 2 3; do SEEDS="$seeds" bash allen_bot/rwq.sh $MAIN > out/loop/sweep${r}_$k.txt 2>&1 & done; wait; fi
  $LL join $PROCS $r $(finished "$seeds") $([ $r = 1 ] && echo "${MORE:-}") 2>&1 | tee out/loop/join$r.txt; rc=${PIPESTATUS[0]}
  [ $rc = 9 ] && { echo "$(date +%H:%M) LOOPEND round $r: nobody beats our net any more"; exit 0; }; [ $rc = 0 ] || { echo "LOOPFAIL join $rc"; exit 1; }
  # D215: what the new bots do, and the wins that this does not explain, to look through (a failure here stops nothing)
  T="env $ENVV nice -n 5 python -W ignore -m allen_bot.tendency"; $T collect $PROCS $MAIN out/loop/bots$r.npz 2400 $(finished "$seeds") > out/loop/wins$r.txt 2>&1 && $T look out/loop/bots$r.npz >> out/loop/wins$r.txt 2>&1 && $T wins out/loop/bots$r.npz >> out/loop/wins$r.txt 2>&1; echo "$(date +%H:%M) WINS out/loop/wins$r.txt"
  $LL pool > out/loop/pool$r.txt || exit 1; n=LL_$r
  IDEA=100 INIT=$MAIN WORKERS=${WORKERS:-6} ENVS=${ENVS:-384} NAV=0 SKIP_EVAL=1 PREFLIGHT=${PF:-warn} ENT=0.003 EPOCHS=2 CRITIC_EXTRA=0 MB=1024 ARENAS=rooms,maze,enclosed,square,temple,pinball \
   POOL="$(sed -n 1p out/loop/pool$r.txt)" POOLW="$(sed -n 2p out/loop/pool$r.txt)" \
   EXTRA="--seed 37$r --pool-live --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --stick-lock --lstm 128 --lstm-context 240 --foresee 0.05" bash allen_bot/xs.sh $n ${STEPS:-8000000} > out/loop/$n.log 2>&1
  [ -f runs/xs/$n/final.pt ] || { echo "$(date +%H:%M) LOOPFAIL $n $(cat runs/xs/$n/STOPPED.txt 2>/dev/null) $(tail -2 out/loop/$n.log)"; exit 1; }
  # 6M, 7M and the end; the last checkpoint is the end once more
  python -m allen_bot.avgnet nets/avg/$n.pt $(ls runs/xs/$n/ckpt_*M.pt | sort -t_ -k3 -V | tail -3 | head -2) runs/xs/$n/final.pt > /dev/null || exit 1
  $LL check $PROCS $r nets/avg/$n.pt 2>&1 | tee out/loop/check$r.txt; [ ${PIPESTATUS[0]} = 0 ] || { echo "LOOPFAIL check"; exit 1; }
  echo "$(date +%H:%M) ROUNDDONE $r"
done; echo LOOPALL
