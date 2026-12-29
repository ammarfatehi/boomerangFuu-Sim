#!/usr/bin/env bash
# D206: the two practice bots that punish our dash (PA, PK of D205) in the pool. PU = a finished 20M net goes on for 4.5M with them, PC = the same without them. Same start, same seed.
#   puq.sh START.pt PA.pt PK.pt     KINDS SEED STEPS. Then an average of 3M, 4M and the end, and the exam with 960 rounds a bot.
set -u -o pipefail; cd "$(dirname "$0")/.."; mkdir -p out/pu runs/xs nets/avg; X=$HOME/src/bfu-train; s=${SEED:?}; export INIT=$1 ALLEN_MENU_OPEN=0
last=""
after() {  # a finished run: gate, average of the last nets, exam
  local n=$1; renice -n 15 -p "$(exec sh -c 'echo $PPID')" > /dev/null 2>&1
  GATE_ONLY=1 PREFLIGHT=${PF:-warn} ARENAS=rooms,maze,enclosed,square,temple,pinball bash allen_bot/xs.sh "$n" 0
  echo "$(date +%H:%M) RUN $n $(tail -1 runs/xs/$n/preflight.txt)"
  python -m allen_bot.avgnet nets/avg/$n.pt runs/xs/$n/ckpt_3M.pt runs/xs/$n/ckpt_4M.pt runs/xs/$n/final.pt > /dev/null
  GAMES=960 bash allen_bot/ckexam.sh out/pu $n=nets/avg/$n.pt | grep -v EXAMDONE
}
for k in ${KINDS:-PU PC}; do n=${k}_s$s; mkdir runs/xs/$n.taken 2>/dev/null || continue
  P=""; W=""; [ $k = PU ] && { P=" past:$2 past:$3"; W=" 2 2"; }
  IDEA=78 WORKERS=${WORKERS:-6} ENVS=384 NAV=0 SKIP_EVAL=1 GATE_LATER=1 PREFLIGHT=${PF:-warn} ENT=0.003 ARENAS=rooms,maze,enclosed,square,temple,pinball \
   POOL="mickbot juker $X/runs/xs/ns_s2/final.pt $X/runs/xs/hot_s1/final.pt $X/runs/xs/mid_s1/final.pt $X/ckpt/d73.pt aimbot:1.0$P" POOLW="--pool-weights 2 2 0.5 0.5 0.5 2 2$W" \
   EXTRA="--seed 33$s --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --stick-lock --lstm 128 --lstm-context 240 --foresee 0.05" nice -n 10 bash allen_bot/xs.sh $n "${STEPS:-4500000}" > out/pu/$n.log 2>&1
  [ -f runs/xs/$n/final.pt ] || { echo "$(date +%H:%M) FAILED $n $(cat runs/xs/$n/STOPPED.txt 2>/dev/null) $(grep FAIL out/pu/$n.log | head -2)"; continue; }
  [ -n "$last" ] && wait "$last"  # one exam at a time
  after "$n" & last=$!  # the next run starts now; the exam takes the cores that are left over (ONEBYONE=1: one after the other, as before)
  [ -n "${ONEBYONE:-}" ] && wait "$last"
done; wait; echo PUDONE
