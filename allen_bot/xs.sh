#!/usr/bin/env bash
# One command: train a duel net against a fixed opponent pool, then check it (D84).
#   bash allen_bot/xs.sh NAME TOTAL_DECISIONS
# Steps: train_ppo (rollout workers) -> gate.py (training env vs tournament harness must agree)
#        -> field_eval.py (round win rate vs the real field). Everything lands in runs/xs/NAME/.
# Env knobs: POOL ("ckpt.pt mickbot ..."), POOLW ("--pool-weights ..."), INIT, ENVS, WORKERS, T, MB, EPOCHS,
#            CRITIC_EXTRA, ENT, LR, KL, ARENAS, EXTRA (extra train_ppo args), GATE_OPP, SKIP_EVAL=1, GATE_N, GATE_WARN=1.
# Tuned 2026-12-21 (D84): T=16 (update twice as often) beat T=32 on both machines; target-kl 0.02/0.04 and
# 1 or 4 epochs on the Mac were worse. Single 6-minute runs vary by about +-0.1 in win rate.
# Run from the repo root with the venv active. Machine defaults: Mac = 6 workers, 2 epochs (slow GPU step,
# fast cores); Linux/WSL = 8 workers, 4 epochs (fast GPU step, slower cores, 12 GB WSL cap).
set -u -o pipefail
NAME=$1; TOTAL=$2
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
if [ "$(uname)" = "Darwin" ]; then
  : "${WORKERS:=6}" "${ENVS:=384}" "${EPOCHS:=2}" "${CRITIC_EXTRA:=0}" "${MB:=1024}" "${D73:=ckpt/d73.pt}"
else
  : "${WORKERS:=8}" "${ENVS:=512}" "${EPOCHS:=4}" "${CRITIC_EXTRA:=2}" "${MB:=4096}" "${D73:=$HOME/bfu-d51/runs/lg75/r3/M/final.pt}"
fi
: "${POOL:=$D73 mickbot}" "${POOLW:=--pool-weights 0.001 1}" "${GATE_OPP:=mickbot}"
export PYTHONPATH="$ROOT" ALLEN_BIAS_DIR=1 ALLEN_WORKER_THREADS=1 OMP_NUM_THREADS=2
export ALLEN_ARENAS="${ARENAS:-rooms,maze,enclosed,square,temple,pinball}"
D=runs/xs/$NAME; mkdir -p "$D"
{ echo "commit $(git rev-parse --short HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l | tr -d ' ')"
  echo "host $(hostname) $(uname -sm)"; echo "arenas $ALLEN_ARENAS"; echo "pool $POOL $POOLW"; date; } > "$D/manifest.txt"
# shellcheck disable=SC2086
python -m allen_bot.train_ppo --total "$TOTAL" --out "$D" --no-resume ${INIT:+--init $INIT} --path-feats \
  --reward kill=1.0 win=0 death=-0.15 unarmed_death=0 throw_cost=0 parry=0 w_armed=0 w_aim=0 w_danger=0 w_nav=0.1 \
  --ent "${ENT:-0.01}" --lr "${LR:-3e-4}" --target-kl "${KL:-0.01}" --gamma 0.998 --frame-skip 2 --privileged-critic \
  --snapshot-prob 1.0 --pool-ckpts $POOL $POOLW --snapshot-every 1000000000000 \
  --active-players 2 --learner-seats 1 --envs "$ENVS" --workers "$WORKERS" --num-steps "${T:-16}" \
  --minibatch-size "$MB" --update-epochs "$EPOCHS" --critic-extra-epochs "$CRITIC_EXTRA" \
  --save-every-steps 1000000 --eval-every-steps 1000000000 ${EXTRA:-} > "$D/train.log" 2>&1
rc=$?; echo "train rc=$rc"; [ $rc -ne 0 ] && { tail -5 "$D/train.log"; exit $rc; }
[ "${SKIP_EVAL:-0}" = "1" ] && exit 0
export OMP_NUM_THREADS=1
# A failed gate means the training score is not real: stop there and exit non-zero (GATE_WARN=1 goes on regardless).
python -m allen_bot.gate "$D/final.pt" "$GATE_OPP" --episodes "${GATE_N:-800}" --procs "$WORKERS" 2>"$D/gate.err" | tee "$D/gate.txt"
rc=$?
if [ $rc -ne 0 ]; then
  grep -q '^GATE' "$D/gate.txt" || { echo "gate crashed:"; tail -5 "$D/gate.err"; exit 1; }
  [ "${GATE_WARN:-0}" = "1" ] || exit 1
fi
python -m allen_bot.field_eval "$D/final.pt" --rounds 240 --procs "$WORKERS" --out "$D/field.json" 2>"$D/field.err" | tee "$D/field.txt" \
  || { echo "field_eval failed:"; tail -5 "$D/field.err"; exit 1; }
