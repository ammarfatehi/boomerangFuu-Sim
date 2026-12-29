#!/usr/bin/env bash
# D226 (Allen): a meta bot from nothing: the main bot's own recipe and practice bots, only the pay is random (randpay.py; no circumstances). ARM A has our main bot as one more opponent, ARM B has not.
#   scratchq.sh MAIN.pt ARM SEED [STEPS]        -> runs/xs/S<ARM>_<SEED>
set -u -o pipefail; cd "$(dirname "$0")/.."; main=$1 arm=$2 s=$3; mkdir -p out/rw out/scratch runs/xs; export ALLEN_MENU_OPEN=0 LEAGUE=${LEAGUE:-league}; unset INIT
V=$(PYTHONPATH=. python -m allen_bot.randpay shell "$s" "$main") || exit 1; eval "$V"; O=$(echo "$O" | sed 's/w_nav=[^ ]*/w_nav=0.1/')  # who starts from nothing has to find his enemy first
P=$(PYTHONPATH=. python -c "from allen_bot.leagueloop import PRACTICE, RECIPE; print(' '.join(PRACTICE)); print(*RECIPE)"); pool=$(echo "$P" | sed -n 1p) w=$(echo "$P" | sed -n 2p)
[ "$arm" = A ] && pool="$pool past:$main" w="$w 2"
echo "S${arm}_$s $T: $O" | tee "out/scratch/S${arm}_$s.pay"
IDEA=$([ "$arm" = A ] && echo 117 || echo 118) WORKERS=6 ENVS=384 NAV=0.1 SKIP_EVAL=1 PREFLIGHT=${PF:-warn} ENT=0.003 EPOCHS=2 CRITIC_EXTRA=0 MB=1024 ARENAS=rooms,maze,enclosed,square,temple,pinball POOL="$pool" POOLW="--pool-weights $w" \
 EXTRA="--seed 4$s --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --stick-lock --lstm 128 --lstm-context 240 --foresee 0.05 --shaping-anneal 0.7 --shaping-floor 0 $O" \
 bash allen_bot/xs.sh "S${arm}_$s" "${4:-20000000}" > "out/scratch/S${arm}_$s.log" 2>&1
echo "$(date +%H:%M) SDONE S${arm}_$s $(ls "runs/xs/S${arm}_$s/final.pt" 2>/dev/null)" | tee -a out/scratch/done.txt
