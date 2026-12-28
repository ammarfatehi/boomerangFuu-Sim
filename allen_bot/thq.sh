#!/usr/bin/env bash
# D191: a thrower of our own: no slashes, "keep holding or stop?" on (Allen: "a lead agent that is really good at all the throwing and recalling stuff").
# KIND TC = LK_s6 goes on (it recalls and throws already), 4.5M. KIND TH = from scratch, 20M. Then: how it plays (throwwhy), the exam, and our nets against it.
set -u -o pipefail; cd "$(dirname "$0")/.."; mkdir -p out/th runs/xs nets/start; X=$HOME/src/bfu-train; K=$HOME/src/bfu-sk/runs/xs
[ -n "${VIRTUAL_ENV:-}" ] || source $X/.venv/bin/activate
export ALLEN_MENU_OPEN=0
k=${KIND:-TC}; s=${SEED:-6}; n=${TAG:-}${k}_s$s
if [ $k = TC ]; then
  export INIT=nets/start/TH_s$s.pt; NV=0; N=${STEPS:-4500000}; FADE=""; sd=32$s
  [ -f $INIT ] || python -c "
import sys, torch
d = torch.load(sys.argv[1], map_location='cpu', weights_only=True); d['actor_enc.keep'] = torch.tensor(1.0); d['actor_enc.no_slash'] = torch.tensor(1.0)
for i in (1, 2):
    for w in ('weight', 'bias'): d[f'actor_heads.{i}.{w}'] = d[f'actor_heads.{i}.{w}'] * 0
torch.save(d, sys.argv[2])" $K/LK_s$s/final.pt $INIT
else NV=0.1; N=${STEPS:-20000000}; FADE="--shaping-anneal 0.3"; sd=21$s; fi
[ -f runs/xs/$n/final.pt ] || IDEA=68 WORKERS=${WORKERS:-6} ENVS=384 NAV=$NV SKIP_EVAL=1 PREFLIGHT=${PF:-stop} ENT=0.003 ARENAS=rooms,maze,enclosed,square,temple,pinball \
 POOL="mickbot juker $X/runs/xs/ns_s2/final.pt $X/runs/xs/hot_s1/final.pt $X/runs/xs/mid_s1/final.pt $X/ckpt/d73.pt aimbot:1.0" POOLW="--pool-weights 2 2 0.5 0.5 0.5 2 2" \
 EXTRA="--seed $sd --pool-by-time --recall-feats --menu --rel-inputs --true-inputs --stick-lock $FADE --lstm 128 --lstm-context 240 --foresee 0.05 --hold --no-slash" nice -n 10 bash allen_bot/xs.sh $n $N > out/th/$n.log 2>&1
[ -f runs/xs/$n/final.pt ] || { echo "$(date +%H:%M) FAILED $n: $(cat runs/xs/$n/STOPPED.txt 2>/dev/null) $(grep FAIL out/th/$n.log | head -3)"; exit 1; }
echo "$(date +%H:%M) RUN $n $(tail -1 runs/xs/$n/preflight.txt)"
export FLD=$HOME/bfu-field PYTHONPATH=$PWD ALLEN_ARENAS=rooms,maze,enclosed,square,temple,pinball ALLEN_BIAS_DIR=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ALLEN_RUST_BOTS=1
T=$PWD/runs/xs/$n/final.pt
python -m allen_bot.throwwhy 5 out/th/play_$n.json $T rival:ian,rival:chiraag,rival:ammar,mickbot,juker,aimbot:1.0 own 2>&1 | grep win
python -m allen_bot.throwwhy 4 out/th/vs_$n.json $K/LK_s4/final.pt,$K/LK_s6/final.pt,$HOME/src/bfu-r2/nets/avg/CO1.pt past:$T own 2>&1 | grep win
echo THDONE
