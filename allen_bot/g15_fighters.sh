# D134. g15.sh NAME START SEED [STEPS]   GN_s0 / GN_s1 (same start, seed, own start as teacher at .2, 15M) plus three scripted fighters
. ./platlib2.sh
N=${4:-15000000}; A6="rooms,maze,enclosed,square,temple,pinball"; K="@0,1,2,3,4,5,6,7,8,9"; export PYTHONPATH=. ALLEN_BIAS_DIR=1
run $1 $N INIT=$R/$2/final.pt ENT=0.003 ARENAS=$A6 EXTRA="--seed $3 --pool-by-time --teach $R/$2/final.pt$K --teach-coef 0.2 --teach-floor 0.2" \
  POOL="$VP aimbot:1.0 fighter:counter fighter:gunner fighter:ambusher" POOLW="--pool-weights 2 2 0.5 0.5 0.5 2 2 2 2 2"
[ $N -lt 1000000 ] && exit
[ -f $R/$1/final.pt ] || { echo "DONE $1 without a net: $(cat $R/$1/STOPPED.txt 2>/dev/null)"; exit; }
for o in field:20261221: re122:888001:ammar,chiraag,self; do IFS=: read f s k <<< "$o"
  OMP_NUM_THREADS=1 python -m allen_bot.field_eval $R/$1/final.pt --rounds 240 --procs 4 --seed $s ${k:+--opps $k} --out $R/$1/$f.json > $R/$1/$f.txt 2> $R/$1/$f.err; done
python fshow.py $1; echo "DONE $1"
