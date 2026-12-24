# D133. g14.sh fixed|styles NAME START SEED [STEPS]   does variety in style carry over to an opponent nobody met? No Juker anywhere: start (Mick only), pool.
. ./platlib2.sh
N=${5:-15000000}; A6="rooms,maze,enclosed,square,temple,pinball"; export PYTHONPATH=. ALLEN_BIAS_DIR=1
case $1 in
  fixed) SP="mickbot $R/ns_s2/final.pt $R/hot_s1/final.pt $R/mid_s1/final.pt ckpt/d73.pt aimbot:1.0"; PW="2 0.5 0.5 0.5 2 2";;
  styles) SP="mickbot ckpt/d73.pt aimbot:1.0 $R/ST_thrower/final.pt $R/ST_nodash/final.pt $R/ST_rusher/final.pt"; PW="1 1 1 1 1 1";;
  *) exit 1;; esac
run $2 $N INIT=$R/$3/final.pt ENT=0.003 ARENAS=$A6 EXTRA="--seed $4 --pool-by-time" POOL="$SP" POOLW="--pool-weights $PW"
[ -f $R/$2/final.pt ] || { echo "DONE $2 without a net: $(cat $R/$2/STOPPED.txt 2>/dev/null)"; exit; }
for o in field:20261221: re122:888001:ammar,chiraag,self,juker; do IFS=: read f s k <<< "$o"
  OMP_NUM_THREADS=1 python -m allen_bot.field_eval $R/$2/final.pt --rounds 240 --procs 4 --seed $s ${k:+--opps $k} --out $R/$2/$f.json > $R/$2/$f.txt 2> $R/$2/$f.err; done
python fshow.py $2; echo "DONE $2"
