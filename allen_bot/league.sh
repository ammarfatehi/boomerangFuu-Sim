#!/usr/bin/env bash
# D156: eight practice bots from scratch, each paid a little extra for its own style, that only ever play each other.
#   bash allen_bot/league.sh DIR [GENERATIONS=5] [STEPS=1000000] ["bots"]
# One generation = every bot trains STEPS decisions against the newest version of all eight (itself too) and four older ones.
# The help at the start (shaping) fades over the first .6 of all generations together, as in one run of that length.
# To add generations to a finished league, pass the old number as FADE (FADE=5 ... 10), or the help comes back.
# Kept: DIR/<bot>/gen_<g>.pt. Goes on where it stopped (a finished generation is skipped, a half one starts from its last save).
set -u -o pipefail
D=$1; GENS=${2:-5}; STEP=${3:-1000000}; BOTS=${4:-"thrower slasher spammer keeper rusher counter careful walker"}
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
export PYTHONPATH="$ROOT" ALLEN_BIAS_DIR=1 ALLEN_RUST_BOTS="${ALLEN_RUST_BOTS:-1}" ALLEN_WORKER_THREADS=1 OMP_NUM_THREADS=2 ALLEN_MENU_OPEN=0
export ALLEN_ARENAS=rooms,maze,enclosed,square,temple,pinball
death=-0.15
style() { death=-0.15; case $1 in
  thrower) S="slash_kill=-0.75";;                 # a kill by slash is worth .25
  slasher) S="disc_kill=-0.75";;                  # a kill by disc is worth .25
  spammer) S="throw=0.05";;
  keeper)  S="far=0.03";;                         # a second further than 8 units away
  rusher)  S="near=0.1 dash=0.03"; death=0;;
  counter) S="parry=0.3";;
  careful) S=""; death=-1;;
  walker)  S="dash=-0.1";;
  *) echo "unknown bot $1"; exit 1;; esac; }
i=0
for b in $BOTS; do style "$b"; done
for g in $(seq 1 "$GENS"); do
  i=0
  for b in $BOTS; do
    i=$((i + 1)); O=$D/$b; mkdir -p "$O"
    [ -f "$O/gen_$g.pt" ] && continue
    style "$b"
    if [ "$g" = 1 ]; then POOL=(self); W=(1); HOW=(--no-resume --self-every $((STEP / 5)))
    else
      p=$((g - 1)); POOL=(); W=(); HOW=(); rm -f "$O/final.pt"
      for x in $BOTS; do POOL+=("past:$D/$x/gen_$p.pt"); W+=(1); done
      if [ "$p" -gt 1 ]; then  # four older ones, others every time
        for x in $(python - "$g" "$i" $BOTS <<'PY'
import random, sys
g, i, bots = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
print(*random.Random(100 * g + i).sample([f"{b}/gen_{k}" for b in bots for k in range(1, g - 1)], min(4, len(bots) * (g - 2))))
PY
        ); do POOL+=("past:$D/$x.pt"); W+=(0.5); done
      fi
    fi
    # shellcheck disable=SC2086
    nice -n 10 python -m allen_bot.train_ppo --total $((g * STEP)) --shaping-anneal "$(python -c "print(0.6 * ${FADE:-$GENS} / $g)")" --out "$O" ${HOW[@]+"${HOW[@]}"} --path-feats \
      --reward kill=1.0 win=0 death=$death unarmed_death=0 throw_cost=0 parry=0 w_armed=0 w_aim=0 w_danger=0 w_nav=0.1 --bias $S \
      --ent 0.003 --lr 3e-4 --target-kl 0.01 --gamma 0.998 --frame-skip 2 --privileged-critic --snapshot-prob 1.0 \
      --pool-ckpts "${POOL[@]}" --pool-weights "${W[@]}" --pool-by-time --snapshot-every 1000000000000 \
      --active-players 2 --learner-seats 1 --envs "${ENVS:-384}" --workers "${WORKERS:-6}" --num-steps 16 --minibatch-size 1024 --update-epochs 2 \
      --critic-extra-epochs 0 --save-every-steps 1000000000000 --resume-every-steps $((STEP / 2)) --eval-every-steps 1000000000 \
      --seed $((300 + i)) --recall-feats --menu --rel-inputs --true-inputs >> "$O/train.log" 2>&1
    rc=$?
    [ $rc -eq 0 ] && [ -f "$O/final.pt" ] || { echo "$(date +%H:%M) FAILED $b generation $g rc=$rc: $(tail -2 "$O/train.log" | cut -c1-300)"; exit 1; }
    cp "$O/final.pt" "$O/gen_$g.pt"
    echo "$(date +%H:%M) $b generation $g done"
  done
done
echo LEAGUEDONE
