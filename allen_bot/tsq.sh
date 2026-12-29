#!/usr/bin/env bash
# D192: the menu in two steps. K2 = the recipe (LK) with the D170 dash fix, which LK lacked; TS = K2 + --two-step; TH = TS + --hold ("keep holding or stop?"). AL = K2 + --aim-lock, AT = TS + --aim-lock (D197). LP = K2 + rounds from 1 to 4 s before a loss, more of them as the win rate rises (D199). 20M, seeds 214 to 216. OV = K2 + --overlap (play while learning; under an hour).
# Several of these may run side by side: each run is taken once (runs/xs/NAME.taken). A run left half done by a crash: remove its .taken by hand. SEEDS, KINDS, STEPS, TAG.
set -u -o pipefail; cd "$(dirname "$0")/.."; mkdir -p out/av runs/xs nets/avg; X=$HOME/src/bfu-train
[ -n "${VIRTUAL_ENV:-}" ] || source $X/.venv/bin/activate
export ALLEN_MENU_OPEN=0
last=""; later=1; [ -n "${TAG:-}" ] && later=0
after() {  # a finished run: gate, average of the last nets, exam, throw report
  local n=$1; renice -n 15 -p "$(exec sh -c 'echo $PPID')" > /dev/null 2>&1
  GATE_ONLY=1 PREFLIGHT=${PF:-stop} ARENAS=rooms,maze,enclosed,square,temple,pinball bash allen_bot/xs.sh "$n" 0
  echo "$(date +%H:%M) RUN $n $(tail -1 runs/xs/$n/preflight.txt)"
  python -m allen_bot.avgnet nets/avg/$n.pt runs/xs/$n/ckpt_17M.pt runs/xs/$n/ckpt_18M.pt runs/xs/$n/ckpt_19M.pt runs/xs/$n/final.pt > /dev/null
  bash allen_bot/ckexam.sh out/av $n=nets/avg/$n.pt | grep -v EXAMDONE
  FLD=$HOME/bfu-field PYTHONPATH=$PWD OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ALLEN_BIAS_DIR=1 ALLEN_RUST_BOTS=1 ALLEN_ARENAS=rooms,maze,enclosed,square,temple,pinball \
   python -m allen_bot.throwwhy 3 out/av/play_$n.json $PWD/nets/avg/$n.pt rival:ian,rival:chiraag,juker own 2>&1 | grep win
}
for s in ${SEEDS:-4 5 6}; do for k in ${KINDS:-TS K2 TH}; do
  n=${TAG:-}${k}_s$s; mkdir runs/xs/$n.taken 2>/dev/null || continue
  case $k in TS) MORE="--two-step";; TH) MORE="--two-step --hold";; OV) MORE="--overlap";; AL) MORE="--aim-lock";; AT) MORE="--aim-lock --two-step";; LP) MORE="--mid-starts 0.3 --mid-from-win 0.85 0.95 --mid-mix 1 0 0 --mid-lag 1 4 --mid-temp 2 --mid-temp-lag 4";; *) MORE="";; esac
  IDEA=${IDEA:-66} WORKERS=${WORKERS:-6} ENVS=384 NAV=0.1 SKIP_EVAL=1 GATE_LATER=$later PREFLIGHT=${PF:-stop} ENT=0.003 ARENAS=rooms,maze,enclosed,square,temple,pinball \
   POOL="mickbot juker $X/runs/xs/ns_s2/final.pt $X/runs/xs/hot_s1/final.pt $X/runs/xs/mid_s1/final.pt $X/ckpt/d73.pt aimbot:1.0" POOLW="--pool-weights 2 2 0.5 0.5 0.5 2 2" \
   EXTRA="--seed 21$s --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --stick-lock --shaping-anneal 0.3 --lstm 128 --lstm-context 240 --foresee 0.05 $MORE" nice -n 10 bash allen_bot/xs.sh $n "${STEPS:-20000000}" > out/$n.log 2>&1
  [ -f runs/xs/$n/final.pt ] || { echo "$(date +%H:%M) FAILED $n: $(cat runs/xs/$n/STOPPED.txt 2>/dev/null) $(grep FAIL out/$n.log | head -2)"; continue; }
  [ -n "${TAG:-}" ] && { echo "$(date +%H:%M) RUN $n $(tail -1 runs/xs/$n/preflight.txt)"; continue; }
  [ -n "$last" ] && wait "$last"  # one exam at a time
  after "$n" & last=$!  # the next run starts now; the exam takes the cores that are left over (ONEBYONE=1: one after the other, as before)
  [ -n "${ONEBYONE:-}" ] && wait "$last"
done; done
wait; echo TSQDONE
