#!/usr/bin/env bash
# D171: the recipe (FS), but the four practice nets draw their moves ("past:") instead of always taking the likeliest. Seeds 214 to 216; controls = FS_s4 to s6.
# drq.sh LOG WORD: waits until WORD is in LOG. Rerun after a crash: finished runs are skipped.
set -u -o pipefail; cd "$(dirname "$0")/.."; mkdir -p out runs/xs nets; X=$HOME/src/bfu-train
[ -n "${1:-}" ] && until grep -q "$2" "$1"; do sleep 20; done
for s in 4 5 6; do
  n=DR_s$s
  [ -f runs/xs/$n/final.pt ] || WORKERS=6 ENVS=384 SKIP_EVAL=1 PREFLIGHT=warn ENT=0.003 ARENAS=rooms,maze,enclosed,square,temple,pinball ALLEN_MENU_OPEN=0 \
   POOL="mickbot juker past:$X/runs/xs/ns_s2/final.pt past:$X/runs/xs/hot_s1/final.pt past:$X/runs/xs/mid_s1/final.pt past:$X/ckpt/d73.pt aimbot:1.0" POOLW="--pool-weights 2 2 0.5 0.5 0.5 2 2" \
   EXTRA="--seed 21$s --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --shaping-anneal 0.3 --lstm 128 --lstm-context 240 --foresee 0.05" nice -n 10 bash allen_bot/xs.sh $n 20000000 > out/$n.log 2>&1
  [ -f runs/xs/$n/final.pt ] || { echo "FAILED $n"; exit 1; }
  echo "$(date +%H:%M) RUN $n $(ls runs/xs/$n/final.pt 2>&1) $(tail -1 runs/xs/$n/preflight.txt)"
  python -c "from allen_bot.submission_v2 import export; export('runs/xs/$n/final.pt','nets/$n.npz')"
  FLD=$HOME/bfu-field PYTHONPATH=$PWD OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ALLEN_BIAS_DIR=1 ALLEN_RUST_BOTS=1 \
   ALLEN_ARENAS=rooms,maze,enclosed,square,temple,pinball SEED0=9700000 python -m allen_bot.mickcheese 10 480 ammar,chiraag,self nets/$n.npz > out/score_$n.txt 2>&1
  grep MEAN out/score_$n.txt
done
echo DRDONE
