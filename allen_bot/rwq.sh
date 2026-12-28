#!/usr/bin/env bash
# D186: finished nets of the recipe go on, with rewinding (CR, 3M) and without (CO, 4.5M: about the same time; its ckpt_3M is the same number of steps).
# Same start, seed, opponents. The dead moves are off the menu for both. Turn about, then the exam for each. SEEDS, KINDS, PF, TAG, S_CR, S_CO. Finished runs are skipped.
set -u -o pipefail; cd "$(dirname "$0")/.."; mkdir -p out/cx runs/xs nets/start; X=$HOME/src/bfu-train; A=$HOME/src/bfu-aux/runs/xs
[ -n "${VIRTUAL_ENV:-}" ] || source $X/.venv/bin/activate
export ALLEN_MENU_OPEN=0 BFU_SERIAL=1
for s in ${SEEDS:-1 5 6}; do for k in ${KINDS:-CR CO}; do
  n=${TAG:-}${k}${VER:-}_s$s; I=nets/start/FSL_s$s.pt
  [ -f $I ] || python -c "import sys, torch; d = torch.load(sys.argv[1], map_location='cpu', weights_only=True); d['actor_enc.lock'] = torch.tensor(1.0); torch.save(d, sys.argv[2])" $A/FS_s$s/final.pt $I
  [ $k = CR ] && MORE="--rewind 16" N=${S_CR:-4500000} || { MORE=""; N=${S_CO:-4500000}; }
  [ -f runs/xs/$n/final.pt ] || INIT=$I IDEA=63 WORKERS=${WORKERS:-6} ENVS=384 NAV=0 SKIP_EVAL=1 PREFLIGHT=${PF:-stop} ENT=0.003 ARENAS=rooms,maze,enclosed,square,temple,pinball \
   POOL="mickbot juker $X/runs/xs/ns_s2/final.pt $X/runs/xs/hot_s1/final.pt $X/runs/xs/mid_s1/final.pt $X/ckpt/d73.pt aimbot:1.0" POOLW="--pool-weights 2 2 0.5 0.5 0.5 2 2" \
   EXTRA="--seed 31$s --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --stick-lock --lstm 128 --lstm-context 240 --foresee 0.05 $MORE" nice -n 10 bash allen_bot/xs.sh $n $N > out/$n.log 2>&1
  [ -f runs/xs/$n/final.pt ] || { echo "$(date +%H:%M) FAILED $n: $(cat runs/xs/$n/STOPPED.txt 2>/dev/null) $(grep "FAIL" out/$n.log | tail -2 | head -1)"; continue; }
  echo "$(date +%H:%M) RUN $n $(tail -1 runs/xs/$n/preflight.txt)"
  [ -n "${NOEXAM:-}" ] || { bash allen_bot/ckexam.sh out/cx $n=runs/xs/$n/final.pt | grep -v EXAMDONE; [ $k = CO ] && bash allen_bot/ckexam.sh out/cx ${n}_3M=runs/xs/$n/ckpt_3M.pt | grep -v EXAMDONE; }
done; done
echo RWQDONE
