#!/usr/bin/env bash
# D158: our recipe (KC, D151) against today's pool, with extra options.  lstmtrain.sh NAME SEED TOTAL ["--lstm 128 --lstm-context 240"]
set -u -o pipefail
cd "$(dirname "$0")/.."; mkdir -p out runs/xs; X=$HOME/src/bfu-train
WORKERS=6 ENVS=384 SKIP_EVAL=1 PREFLIGHT=${PREFLIGHT:-warn} ENT=0.003 ARENAS=rooms,maze,enclosed,square,temple,pinball ALLEN_MENU_OPEN=0 \
 POOL="mickbot juker $X/runs/xs/ns_s2/final.pt $X/runs/xs/hot_s1/final.pt $X/runs/xs/mid_s1/final.pt $X/ckpt/d73.pt aimbot:1.0" POOLW="--pool-weights 2 2 0.5 0.5 0.5 2 2" \
 EXTRA="--seed $2 --pool-by-time --recall-feats --menu --rel-inputs --true-inputs ${4:-}" nice -n 10 bash allen_bot/xs.sh "$1" "$3"
echo "RUN $1 rc=$? $(ls runs/xs/$1/final.pt 2>&1) $(tail -1 runs/xs/$1/preflight.txt)"
