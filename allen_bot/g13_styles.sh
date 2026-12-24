# D133. g13.sh STYLE START SEED [STEPS]   opponents that learn a playstyle: same recipe, another goal each. Starts have only ever played Mick.
. ./platlib2.sh
N=${4:-5000000}; A6="rooms,maze,enclosed,square,temple,pinball"; export PYTHONPATH=. ALLEN_BIAS_DIR=1
rew() { echo "--reward kill=1.0 win=0 death=$1 unarmed_death=0 throw_cost=$2 parry=0 w_armed=0 w_aim=0 w_danger=0 w_nav=0.1"; }
case $1 in
  thrower) X="--no-slash";;  slasher) X="$(rew -0.15 -0.5)";;  rusher) X="$(rew 0 0)";;  careful) X="$(rew -1 0)";;
  spammer) X="$(rew -0.15 0.05)";;  nodash) X="--dash-cost 0.05";;  *) exit 1;; esac
run ST_$1 $N PREFLIGHT=warn INIT=$R/$2/final.pt ENT=0.003 ARENAS=$A6 EXTRA="--seed $3 --pool-by-time --opp-ramp 15 $X" POOL="$R/GN_s0/final.pt $R/TK_s1/final.pt mickbot aimbot:1.0" POOLW="--pool-weights 2 2 1 1"
[ -f $R/ST_$1/final.pt ] && echo "DONE $1" || echo "DONE $1 without a net: $(cat $R/ST_$1/STOPPED.txt 2>/dev/null) $(tail -2 $R/ST_$1/train.log)"
