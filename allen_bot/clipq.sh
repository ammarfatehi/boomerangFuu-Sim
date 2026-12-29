#!/usr/bin/env bash
# The clip-reward test: copies of BEST.pt against the frozen BEST.pt, the same in everything but the extra pay.   clipq.sh BEST.pt KIND SEED STEPS   (KIND: A clips, B the rule, C nothing)
set -u -o pipefail; cd "$(dirname "$0")/.."; mkdir -p out/cr runs/xs; export ALLEN_MENU_OPEN=0 INIT=$1; k=$2; s=$3; n=CR_$k$s; F=out/cr/$n
case $k in A) mkdir -p "$F"; rm -f "$F"/fakes_* "$F"/STOP; cp g0/guesser.npz g0/base.npz "$F"/; export ALLEN_CLIP_REWARD=$PWD/$F; B="--bias look=.4 cap=.4 fade=1"; PYTHONPATH=. OMP_NUM_THREADS=2 nice -n 12 python -W ignore -m allen_bot.clipreward refit "$F" > "$F.refit" 2>&1 & ;;
  B) B="--bias throw_clash=.4 cap=.4 fade=1 grid=1";; C) B="";; esac
O="--reward kill=1.0 win=0 death=-0.5 unarmed_death=0 throw_cost=0 parry=0 w_armed=0 w_aim=0 w_danger=0 w_nav=0 $B"; echo "$n: $O" | tee "$F.pay"
IDEA=${IDEA:-111} WORKERS=${WORKERS:-4} ENVS=384 NAV=0 SKIP_EVAL=1 PREFLIGHT=${PF:-off} ENT=0.003 EPOCHS=2 CRITIC_EXTRA=0 MB=1024 ARENAS=rooms,maze,enclosed,square,temple,pinball POOL="past:$1" POOLW="--pool-weights 1" \
 EXTRA="--seed 36$s --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --stick-lock --lstm 128 --lstm-context 240 --foresee 0.05 --wild-starts 0.8 --shaping-anneal 0.7 --shaping-floor 0 $O" nice -n 10 bash allen_bot/xs.sh "$n" "$4" > "$F.log" 2>&1
[ "$k" = A ] && touch "$F/STOP"; echo "$(date +%H:%M) CRDONE $n $(ls runs/xs/$n/final.pt 2>&1)"
