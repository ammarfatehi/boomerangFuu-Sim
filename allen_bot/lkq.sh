#!/usr/bin/env bash
# D179/D180: the dead moves off the menu, 20M. LK = recipe (FS) + --stick-lock. GL = LK + the auto router (--goals, no w_nav). Turn about, so both show a first result early.
# Controls: FS_s4 to s6 (field .682 .600 .616 = .633), same seeds. LK answers "does the lock help", GL against LK "does the auto router help".
# lkq.sh [PID NET LOG]: PID is another queue; it is held (not killed) until this one is done, so its next run waits. First NET, the run it is on, has to be finished; it is scored into LOG.
# Rerun after a crash: finished runs are skipped. SEEDS, STEPS, ROUNDS, TAG for a try-out.
set -u -o pipefail; cd "$(dirname "$0")/.."; mkdir -p out runs/xs nets; X=$HOME/src/bfu-train
[ -n "${VIRTUAL_ENV:-}" ] || source $X/.venv/bin/activate
export ALLEN_MENU_OPEN=0
score() { python -c "import sys; from allen_bot.submission_v2 import export; export(sys.argv[1], sys.argv[2])" "$1" "$2"
  FLD=$HOME/bfu-field PYTHONPATH=$PWD OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ALLEN_BIAS_DIR=1 ALLEN_RUST_BOTS=1 ALLEN_ARENAS=rooms,maze,enclosed,square,temple,pinball SEED0=9700000 \
   python -m allen_bot.mickcheese 10 "${GAMES:-480}" ammar,chiraag,self "$2" > "$3" 2>&1; grep MEAN "$3"; }
if [ -n "${1:-}" ]; then
  kill -STOP "$1" && trap 'kill -CONT '"$1" EXIT
  for _ in $(seq 360); do [ -f "$2" ] && ! pgrep -f "xs.sh $(basename "$(dirname "$2")") " > /dev/null && break; sleep 20; done
  # a held shell cannot collect its finished child, which then stays in the process list: the net and its gate are enough
  [ -f "$2" ] || { echo "gave up waiting for $2"; exit 1; }
  (cd "$(dirname "$2")/../../.." && score "$2" "nets/$(basename "$(dirname "$2")").npz" "$3")
fi
for s in ${SEEDS:-4 5 6}; do for k in ${KINDS:-LK GL}; do
  n=${TAG:-}${k}_s$s; [ $k = GL ] && MORE="--goals" NV=0 || MORE="" NV=0.1
  [ -f runs/xs/$n/final.pt ] || WORKERS=6 ENVS=384 NAV=$NV SKIP_EVAL=1 PREFLIGHT=stop ENT=0.003 ARENAS=rooms,maze,enclosed,square,temple,pinball \
   POOL="mickbot juker $X/runs/xs/ns_s2/final.pt $X/runs/xs/hot_s1/final.pt $X/runs/xs/mid_s1/final.pt $X/ckpt/d73.pt aimbot:1.0" POOLW="--pool-weights 2 2 0.5 0.5 0.5 2 2" \
   EXTRA="--seed 21$s --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --shaping-anneal 0.3 --lstm 128 --lstm-context 240 --foresee 0.05 --stick-lock $MORE" nice -n 10 bash allen_bot/xs.sh $n "${STEPS:-20000000}" > out/$n.log 2>&1
  [ -f runs/xs/$n/final.pt ] || { echo "$(date +%H:%M) FAILED $n: $(cat runs/xs/$n/STOPPED.txt 2>/dev/null)"; continue; }
  echo "$(date +%H:%M) RUN $n $(tail -1 runs/xs/$n/preflight.txt)"
  score runs/xs/$n/final.pt nets/$n.npz out/score_$n.txt
  if [ $k = GL ]; then A=$HOME/src/bfu-aux/runs/xs; K=$HOME/src/bfu-rk/runs/xs
    PYTHONPATH=$PWD OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ALLEN_BIAS_DIR=1 ALLEN_RUST_BOTS=1 ALLEN_ARENAS=rooms,maze,enclosed,square,temple,pinball \
     python -m allen_bot.goaluse runs/xs/$n/final.pt "${ROUNDS:-600}" mickbot juker past:$A/KC_s5/final.pt past:$K/KC_s2x/final.pt 2>&1 | grep -v -i warn | tee out/use_$n.txt; fi
done; done
echo LKQDONE
