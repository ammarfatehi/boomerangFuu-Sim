#!/usr/bin/env bash
# D191: the Mac folder gets exactly the code of the last commit, never single files (the D170 fix sat in the worktree for a day while every run trained without it).
#   bash allen_bot/macsync.sh bfu-th     (from Windows, in the worktree; a folder in which nothing runs)
# Only allen_bot/ is replaced; the simulator (bfu_sim, built there) stays, and is compared. The commit lands in allen_bot/COMMIT, which xs.sh writes into every run's manifest.
set -eu; cd "$(dirname "$0")/.."; d=$1
[ -z "$(git status --porcelain -uno -- allen_bot)" ] || { echo "commit first:"; git status --short -uno -- allen_bot; exit 1; }
ssh laptop "pgrep -fl 'src/$d/|runs/xs' | grep -c 'src/$d/' || true; mkdir -p ~/src/$d"
git -c core.autocrlf=false archive HEAD allen_bot | ssh laptop "tar -xf - -C ~/src/$d && find ~/src/$d/allen_bot -type f \( -name '*.py' -o -name '*.sh' \) -exec perl -pi -e 's/\r\$//' {} +"
# Practice and controls use the MickBot of 3570d78, which is in the simulator built there; the newer one (e7f9e90, ported too) is stronger and would be another opponent.
git show 3570d78:allen_bot/mickbot.py | tr -d '\r' | ssh laptop "cat > ~/src/$d/allen_bot/mickbot.py"
git rev-parse --short HEAD | tr -d '\r' | ssh laptop "cat > ~/src/$d/allen_bot/COMMIT"
for f in $(git ls-files bfu_sim | grep '\.py$'); do echo "$(tr -d '\r' < $f | sha1sum | cut -c1-40) $f"; done > /tmp/simsum
ssh laptop "cd ~/src/$d; tr -d '\r' | while read h f; do [ \"\$(tr -d '\r' < \$f 2>/dev/null | shasum | cut -c1-40)\" = \$h ] || echo \"sim differs: \$f\"; done" < /tmp/simsum
# The fast simulator (dash and disc paths in Rust) was built in ~/src/bfu-speed: taken over as long as it knows the same sim_core as this commit, else everything runs on slow numpy, and the last line says so.
git -c core.autocrlf=false archive HEAD sim_core bfu_sim data tournament training pyproject.toml | ssh laptop "mkdir -p ~/src/$d/.new && tar -xf - -C ~/src/$d/.new && cd ~/src/$d && for x in data tournament training pyproject.toml bfu_sim sim_core; do [ -e \$x ] || cp -R .new/\$x .; done; cmp -s <(cat .new/sim_core/src/allen_{path,net}.rs | tr -d '\r') <(cat ~/src/bfu-speed/sim_core/src/allen_{path,net}.rs | tr -d '\r') && cp ~/src/bfu-speed/bfu_sim/_sim_core*.so bfu_sim/ && cp .new/sim_core/src/allen_{path,net}.rs sim_core/src/
 source ~/src/bfu-train/.venv/bin/activate; PYTHONPATH=. python -W ignore -c \"from allen_bot import fastnet, fastpath; print('fast paths:', fastpath.available(), 'fast nets:', fastnet.available())\"; PYTHONPATH=. python -W ignore -m allen_bot.speedups note"
echo "$d = $(git rev-parse --short HEAD)"
