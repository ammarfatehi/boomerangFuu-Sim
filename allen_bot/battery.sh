#!/usr/bin/env bash
# Allen, 2026-12-30: "it is okay to train on my laptop as long as it is above 50% battery, even if there's no charger."
#   battery.sh ok          exit 0: on the charger, or above 50% (also: a machine without a battery)
#   battery.sh wait        comes back once that is so
#   battery.sh watch PID   as long as PID lives: pauses it and all it started at 50% or less without the charger, goes on when the charger is back (or the battery above 55%)
LOW=${BATTERY_LOW:-50}; EVERY=${BATTERY_EVERY:-30}
level() { command -v pmset > /dev/null || { echo ac; return; }; local b; b=$(pmset -g batt); case "$b" in *"'AC Power'"*) echo ac;; *) b=$(echo "$b" | grep -o '[0-9]*%' | head -1); echo "${b%\%}";; esac; }
over() { local l; l=$(level); [ "$l" = ac ] || [ -z "$l" ] || [ "$l" -gt "$1" ]; }
tree() { echo "$1"; local c; for c in $(pgrep -P "$1"); do tree "$c"; done; }
case "$1" in
  ok) over "$LOW";;
  wait) over "$LOW" || echo "$(date +%H:%M) battery at $(level)%, not charging: waits for the charger" >&2; while ! over "$LOW"; do sleep "$EVERY"; done;;
  watch) off=0
    while kill -0 "$2" 2> /dev/null; do
      if [ $off = 0 ] && ! over "$LOW"; then kill -STOP $(tree "$2") 2> /dev/null; off=1; echo "$(date +%H:%M) paused, battery at $(level)%"
      elif [ $off = 1 ] && over $((LOW + 5)); then kill -CONT $(tree "$2") 2> /dev/null; off=0; echo "$(date +%H:%M) goes on, $(level)"; fi
      sleep "$EVERY"
    done;;
  *) echo "battery.sh ok | wait | watch PID"; exit 2;;
esac
