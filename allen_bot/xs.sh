#!/usr/bin/env bash
# NOT BY HAND: `bfu start PLAN.toml` starts trainings and calls this (TOOLS.md). One training: a duel net against a fixed opponent pool, then its checks (D84).
#   bash allen_bot/xs.sh NAME TOTAL_DECISIONS          (ARGS_ONLY=1: only says which arguments the training would get)
# Steps: preflight.py (before and during, D126) -> train_ppo (rollout workers) -> gate.py (training env vs tournament harness must agree)
#        -> field_eval.py (round win rate vs the real field). Everything lands in runs/xs/NAME/.
# It waits in the line of the machine (trainq.py: what runs and waits, `python3 allen_bot/trainq.py`; ALLEN_QUEUE=off: not).
# Env knobs: POOL ("ckpt.pt mickbot ..."), POOLW ("--pool-weights ..."), INIT, ENVS, WORKERS, T, MB, EPOCHS,
#            CRITIC_EXTRA, ENT, LR, KL, LAMBDA (.80 from scratch, .95 with INIT: D257), OLD_INPUTS="why" (without the standard inputs, standard.py: a control), ARENAS, EXTRA (extra train_ppo args), GATE_OPP, SKIP_EVAL=1, GATE_N, GATE_WARN=1, PREFLIGHT.
# A stopped run has STOPPED.txt and no final.pt: a script that waits for a run must look for both. Exit 3 = stopped, 4 = never started.
# Tuned 2026-12-21 (D84): T=16 (update twice as often) beat T=32 on both machines; target-kl 0.02/0.04 and
# 1 or 4 epochs on the Mac were worse. Single 6-minute runs vary by about +-0.1 in win rate.
# RESUME=1: goes on from resume.pt of the same NAME (the best of several, bfu_there.Runner.best_of).
# Run from the repo root with the venv active. Machine defaults: Mac = 6 workers, 2 epochs (slow GPU step,
# fast cores); Linux/WSL = 8 workers, 4 epochs (fast GPU step, slower cores, 12 GB WSL cap).
set -u -o pipefail
# 2026-12-30: at least 15 launches written by hand went wrong in 13 days (settings forgotten, asleep, the wrong bot, never really started). `bfu start` checks all of that.
if [ "${BFU_START:-0}" != 1 ] && [ "${ALLEN_BY_HAND:-0}" != 1 ]; then
  echo "NOT STARTED: trainings are started with \`bfu start PLAN.toml\` on the PC (bfu help start; allen_bot/TOOLS.md). It checks the settings, the charger and the folder, and says when it really trains." >&2
  echo "  Something it cannot do? Better teach it (bfu.py, bfu_there.py) than go around it. ALLEN_BY_HAND=1 goes on regardless." >&2; exit 4
fi
NAME=$1; TOTAL=$2
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
if [ "$(uname)" = "Darwin" ]; then
  : "${WORKERS:=6}" "${ENVS:=384}" "${EPOCHS:=2}" "${CRITIC_EXTRA:=0}" "${MB:=1024}" "${D73:=ckpt/d73.pt}"
else
  : "${WORKERS:=8}" "${ENVS:=512}" "${EPOCHS:=4}" "${CRITIC_EXTRA:=2}" "${MB:=4096}" "${D73:=$HOME/bfu-d51/runs/lg75/r3/M/final.pt}"
fi
: "${POOL:=$D73 mickbot}" "${POOLW:=--pool-weights 0.001 1}" "${GATE_OPP:=mickbot}"
export PYTHONPATH="$ROOT" ALLEN_BIAS_DIR=1 ALLEN_RUST_BOTS="${ALLEN_RUST_BOTS:-1}" ALLEN_WORKER_THREADS=1 OMP_NUM_THREADS=2 RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-1}"  # one simulator thread per worker (was 16 on the PC): same rounds, 14% less CPU
export ALLEN_ARENAS="${ARENAS:-rooms,maze,enclosed}" ALLEN_KEPT="${ALLEN_KEPT:-1}"  # Speed 14: the route tables of the maps from the disk (goals.kept)
D=runs/xs/$NAME; [ "${ARGS_ONLY:-0}" = 1 ] && { D=$(mktemp -d); trap 'rm -rf "$D"' EXIT; }; mkdir -p "$D"
# One line for all sessions (trainq.py): a check waits for the check before it, a training for a free place and free memory. Start all runs at once, they take their turns.
QUEUE="python3 -I $ROOT/allen_bot/trainq.py"
turn() {  # train|check [-- the training's arguments: its memory depends on them] -> how many processes it may use, once it is our turn
  local n; n=$($QUEUE take "$1" "$NAME" --pid $$ --total "$TOTAL" "${@:2}")
  [[ $n =~ ^[1-9]$ ]] || { echo "queue: no answer, $NAME goes on without it" >&2; n=4; }
  echo "$n"
}
done_with() { $QUEUE give "$1" --pid $$ > /dev/null; }
final_gate() {  # the finished net against the real match, always (D126); here it only reports. GATE_LATER=1: not in this call; GATE_ONLY=1: nothing else
  [ "$PREFLIGHT" = off ] || { local p; p=$(QUEUE_FIRST=1 turn check); OMP_NUM_THREADS=1 python -m allen_bot.gate "$D/final.pt" mickbot --episodes 400 --procs "$p" > "$D/gate.txt" 2> "$D/gate.err"
    done_with check
    { grep '^GATE' "$D/gate.txt" || echo "GATE ERROR: no verdict, see gate.err"; } >> "$D/preflight.txt"; }
}
if [ "${GATE_ONLY:-0}" = 1 ]; then : "${PREFLIGHT:=stop}"; final_gate; exit 0; fi
{ echo "commit $(cat allen_bot/COMMIT 2>/dev/null || git rev-parse --short HEAD) dirty=$(git status --porcelain --untracked-files=no 2>/dev/null | wc -l | tr -d ' ')"
  echo "host $(hostname) $(uname -sm)"; echo "arenas $ALLEN_ARENAS"; echo "pool $POOL $POOLW"; [ "${ARGS_ONLY:-0}" = 1 ] || [ "${LOOK:-0}" = 2 ] || echo "fast paths $(python -W ignore -c 'from allen_bot import fastnet, fastpath; print(fastpath.available(), "nets", fastnet.available())' 2>&1 | tail -1)"; date; } > "$D/manifest.txt"
rm -f "$D/STOPPED.txt" "$D/preflight.txt"
# never on slow code: older than the newest speedup this machine has seen, or without the Rust paths (speedups.py; ALLEN_OLD_CODE=1: on purpose)
if [ "${ARGS_ONLY:-0}" != 1 ] && [ "${LOOK:-0}" != 2 ] && ! old=$(python -W ignore -m allen_bot.speedups check 2>&1); then echo "$old" | tail -1 | tee "$D/STOPPED.txt"; exit 4; fi
# D257: from scratch .90 was ahead of .95 with three seeds of three; a run that goes on from a net was not tested and keeps .95
[[ -n "${INIT:-}" || " ${EXTRA:-} " == *" --init "* ]] && : "${LAMBDA:=0.95}" || : "${LAMBDA:=0.80}"
# shellcheck disable=SC2206
ARGS=(--total "$TOTAL" --out "$D" $([ "${RESUME:-0}" = 1 ] || echo --no-resume) ${INIT:+--init $INIT} --path-feats \
  --reward kill=1.0 win=0 death=-0.15 unarmed_death=0 throw_cost=0 parry=0 w_armed=0 w_aim=0 w_danger=0 w_nav=${NAV:-0.1} \
  --ent "${ENT:-0.01}" --lr "${LR:-3e-4}" --target-kl "${KL:-0.01}" --gamma 0.998 --gae-lambda "$LAMBDA" --frame-skip 2 --privileged-critic \
  --snapshot-prob 1.0 --pool-ckpts $POOL $POOLW --snapshot-every 1000000000000 \
  --active-players 2 --learner-seats 1 --envs "$ENVS" --workers "$WORKERS" --num-steps "${T:-16}" \
  --minibatch-size "$MB" --update-epochs "$EPOCHS" --critic-extra-epochs "$CRITIC_EXTRA" \
  --save-every-steps 1000000 --eval-every-steps 1000000000 ${EXTRA:-})
# Every net gets the same inputs (standard.py). OLD_INPUTS="why": this one does not
if [ -z "${OLD_INPUTS:-}" ]; then
  A=(); while IFS= read -r x; do A+=("$x"); done < <(python -W ignore -m allen_bot.standard "$D" "${ARGS[@]}" 2> "$D/inputs.txt")
  tail -1 "$D/inputs.txt" | tee -a "$D/manifest.txt"
  [ ${#A[@]} -ge ${#ARGS[@]} ] || { echo "no standard inputs: $(tail -1 "$D/inputs.txt")" | tee "$D/STOPPED.txt"; exit 4; }
  ARGS=("${A[@]}")
else echo "inputs: NOT the standard ones: $OLD_INPUTS" | tee -a "$D/manifest.txt"; fi
[ "${ARGS_ONLY:-0}" = 1 ] && { printf '%s\n' ARGS "${ARGS[@]}"; exit 0; }
if [ "${LOOK:-0}" != 0 ]; then ALLEN_LOOK=$LOOK CUDA_VISIBLE_DEVICES="" python -m allen_bot.train_ppo "${ARGS[@]}" > "$D/train.log" 2>&1; exit $?; fi  # do they fit together? Seconds, and no place in the line (Speed 12)
# D126: PREFLIGHT=stop (default) | warn (say it, go on: for a control that is meant to do badly) | off
: "${PREFLIGHT:=stop}"
before() { local p rc; p=$(QUEUE_BEFORE=1 QUEUE_NET="${INIT:-scratch}" turn check); OMP_NUM_THREADS=1 python -m allen_bot.preflight before "$D" --procs "$p" -- "${ARGS[@]}"; rc=$?; done_with check; return $rc; }
looking=""  # Speed 11: a check that only warns goes on beside the training. It stood in front of it: 4 minutes at the median, with a place for a training free on the PC
checked() { [ -z "$looking" ] || { $QUEUE first check --pid $$ > /dev/null 2>&1 || true; wait "$looking"; looking=""; }; }  # the check after the run waits for it: both write preflight.txt and take the same place
trap '[ -z "$looking" ] || { pkill -P "$looking"; kill "$looking"; } 2> /dev/null' EXIT
if [ "$PREFLIGHT" = stop ]; then
  before || { echo "preflight before the run: exit $?" > "$D/STOPPED.txt"; exit 4; }
elif [ "$PREFLIGHT" != off ]; then before & looking=$!; fi
[ "$(uname)" = Darwin ] && bash allen_bot/battery.sh wait  # the laptop: on the charger or above 50% (Allen, 2026-12-30)
turn train -- "${ARGS[@]}" > /dev/null
python -m allen_bot.train_ppo "${ARGS[@]}" > "$D/train.log" 2>&1 &
pid=$!
[ "$(uname)" = Darwin ] && { bash allen_bot/battery.sh watch $pid > "$D/battery.log" 2>&1 & }  # pauses at 50% without the charger, goes on with it
[ "$PREFLIGHT" != off ] && { OMP_NUM_THREADS=1 python -m allen_bot.preflight watch "$D" --pid $pid --mode "$PREFLIGHT" > "$D/watch.log" 2>&1 & }
wait $pid; rc=$?; done_with train; echo "train rc=$rc"
[ -f "$D/STOPPED.txt" ] && { echo "stopped by the preflight: $(cat "$D/STOPPED.txt")"; exit 3; }
[ $rc -ne 0 ] && { tail -5 "$D/train.log"; exit $rc; }
checked
if [ "${SKIP_EVAL:-0}" = "1" ]; then  # the finished net against the real match, always (D126); here it only reports
  [ "${GATE_LATER:-0}" = 1 ] || final_gate
  exit 0
fi
export OMP_NUM_THREADS=1; p=$(turn check)
# A failed gate means the training score is not real: stop there and exit non-zero (GATE_WARN=1 goes on regardless).
python -m allen_bot.gate "$D/final.pt" "$GATE_OPP" --episodes "${GATE_N:-800}" --procs "$p" 2>"$D/gate.err" | tee "$D/gate.txt"
rc=$?
if [ $rc -ne 0 ]; then
  grep -q '^GATE' "$D/gate.txt" || { echo "gate crashed:"; tail -5 "$D/gate.err"; exit 1; }
  [ "${GATE_WARN:-0}" = "1" ] || exit 1
fi
python -m allen_bot.field_eval "$D/final.pt" --rounds 240 --procs "$p" --maps "$ALLEN_ARENAS" --out "$D/field.json" 2>"$D/field.err" | tee "$D/field.txt" \
  || { echo "field_eval failed:"; tail -5 "$D/field.err"; exit 1; }
