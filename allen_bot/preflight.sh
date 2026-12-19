# Preflight before ANY league/training launch: every eval path the run depends on must run end to end.
# Usage (from ~/bfu-d51, venv active): bash allen_bot/preflight.sh <ckpt> [pool members...]
# Fails (exit 1) on: gate error, final-eval error, train crash with the exact pool/flags.
set -o pipefail
CK=$1; shift
echo "[preflight] gate (quick) on $CK"
GATE_QUICK=1 python -m allen_bot.gate $CK 0 0 /tmp/pf_gate.json 2>&1 | grep -E "^GATE" | tee /tmp/pf_gate.log
code=${PIPESTATUS[0]}
if [ $code -ne 0 ] && [ $code -ne 3 ]; then echo "[preflight] FAIL: gate exit $code"; exit 1; fi
grep -q "kills6p" /tmp/pf_gate.log || { echo "[preflight] FAIL: gate printed no verdict"; exit 1; }
echo "[preflight] final eval + reach"
python -m allen_bot.league_eval_v2 --ckpts $CK --envs 8 --min-episodes 8 --out /tmp/pf_eval.json > /dev/null 2>/tmp/pf_eval.err || { echo "[preflight] FAIL: league_eval_v2"; tail -5 /tmp/pf_eval.err; exit 1; }
python -m allen_bot.reach --ckpts $CK --n 8 2>&1 | grep -q '^{' || { echo "[preflight] FAIL: reach"; exit 1; }
if [ $# -gt 0 ]; then
  echo "[preflight] 1-update train with pool: $*"
  python -m allen_bot.train_ppo --total 20000 --out /tmp/pf_train --init $CK --path-feats --privileged-critic --frame-skip 2 \
    --pool-ckpts "$@" --pool-live --snapshot-prob 0.5 --active-players 6 --learner-seats 3 --envs 8 --workers 2 > /tmp/pf_train.log 2>&1 \
    || { echo "[preflight] FAIL: train"; grep -A5 Traceback /tmp/pf_train.log | head; exit 1; }
fi
echo "[preflight] OK"
