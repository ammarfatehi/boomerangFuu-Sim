# D134. g16.sh NAME pull|free [STEPS]   can TK_s0 learn to beat the ambusher at all, when it plays nobody else? with / without the pull to its own start
. ./platlib2.sh
N=${3:-5000000}; A6="rooms,maze,enclosed,square,temple,pinball"; export PYTHONPATH=. ALLEN_BIAS_DIR=1
case $2 in pull) X="--teach $R/TK_s0/final.pt@0,1 --teach-coef 0.2 --teach-floor 0.2";; free) X="";; *) exit 1;; esac
run $1 $N INIT=$R/TK_s0/final.pt ENT=0.003 ARENAS=$A6 EXTRA="--seed 83 --pool-by-time $X" POOL="fighter:ambusher ckpt/d73.pt" POOLW="--pool-weights 1 0.001"
echo "DONE $1 $(cat $R/$1/STOPPED.txt 2>/dev/null)"
