#!/usr/bin/env bash
# D170, short proof: do nets that had given up charging take it up again, with the way out and a minimum chance to start (.5%, first 3M of 4M)?
# Start: HS_s4, HS_s5 with a fresh "keep charging" output and a fresh charge row.
set -u; cd "$(dirname "$0")/.."; mkdir -p out runs/xs nets
for s in 4 5; do
  python - $s <<'P'
import sys, torch
from allen_bot.menu import CHARGE_I
sd = torch.load(f"../bfu-hold/runs/xs/HS_s{sys.argv[1]}/final.pt", map_location="cpu", weights_only=True)
for k in ("weight", "bias"): sd[f"actor_heads.1.{k}"].zero_(); sd[f"actor_heads.0.{k}"][CHARGE_I] = 0.
torch.save(sd, f"out/start_{sys.argv[1]}.pt")
P
  [ -f runs/xs/PC_s$s/final.pt ] || INIT=out/start_$s.pt bash allen_bot/lstmtrain.sh PC_s$s 21$s 4000000 "--shaping-anneal 0.3 --lstm 128 --lstm-context 240 --foresee 0.05 --hold --press-min 0.005 --press-min-until 0.75" > out/PC_s$s.log 2>&1
  tail -1 out/PC_s$s.log
done
echo PCDONE
