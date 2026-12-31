#!/usr/bin/env bash
# `bfu start` calls this; by hand only for a folder to test in (TOOLS.md).
# D191: the Mac folder gets exactly the code of the last commit, never single files (the D170 fix sat in the worktree for a day while every run trained without it).
#   bash allen_bot/macsync.sh bfu-th     (from Windows, in the worktree; a folder in which nothing runs)
# Only allen_bot/ is replaced; the simulator (bfu_sim, built there) stays, and is compared. The commit lands in allen_bot/COMMIT, which xs.sh writes into every run's manifest.
set -eu; cd "$(dirname "$0")/.."; d=$1
AT=${AT:-HEAD}  # bfu_speedup.py: another commit than the last
[ $AT != HEAD ] || [ -z "$(git status --porcelain -uno -- allen_bot)" ] || { echo "commit first:"; git status --short -uno -- allen_bot; exit 1; }
ssh laptop "pgrep -fl 'src/$d/|runs/xs' | grep -c 'src/$d/' || true; mkdir -p ~/src/$d"
git -c core.autocrlf=false archive --format=tar.gz $AT allen_bot | ssh laptop "tar -xzf - -C ~/src/$d && find ~/src/$d/allen_bot -type f \( -name '*.py' -o -name '*.sh' \) -exec perl -pi -e 's/\r\$//' {} +"
# Practice and controls use the MickBot of 3570d78, which is in the simulator built there; the newer one (e7f9e90, ported too) is stronger and would be another opponent.
git show 3570d78:allen_bot/mickbot.py | tr -d '\r' | ssh laptop "cat > ~/src/$d/allen_bot/mickbot.py"
git rev-parse --short $AT | tr -d '\r' | ssh laptop "cat > ~/src/$d/allen_bot/COMMIT"
for f in $(git ls-files bfu_sim | grep '\.py$'); do echo "$(tr -d '\r' < $f | sha1sum | cut -c1-40) $f"; done > /tmp/simsum
ssh laptop "cd ~/src/$d; tr -d '\r' | while read h f; do [ \"\$(tr -d '\r' < \$f 2>/dev/null | shasum | cut -c1-40)\" = \$h ] || echo \"sim differs: \$f\"; done" < /tmp/simsum
# The simulator (Rust) has to be the one of this commit. Builds are kept in ~/src/.bfu-sims by the sum of their source, so only the first folder after a change waits for one (about a minute).
# Until 2026-12-30 one build was copied as long as two of its files were the same; after D243 it fitted no more, and a new folder trained on slow numpy with nothing but "fast paths: False" to say so.
T=$(mktemp -d); mkdir "$T/new"; git -c core.autocrlf=false archive $AT sim_core bfu_sim data tournament training pyproject.toml | tar -xf - -C "$T/new"
h() { git show $1:sim_core/src/allen_mick.rs | tr -d '\r' | grep -A1 '^const SOURCE_SHA256' | tail -1; }  # the MickBot above has this sum; the ported rules are the same in both (pcsync.sh does this too)
git show $AT:sim_core/src/allen_mick.rs | tr -d '\r' | sed "s|^$(h $AT)\$|$(h 3570d78)|" > "$T/new/sim_core/src/allen_mick.rs"
tar -czf - -C "$T/new" . | ssh laptop "rm -rf ~/src/$d/.new && mkdir -p ~/src/$d/.new && tar -xzf - -C ~/src/$d/.new"; rm -rf "$T"
tr -d '\r' <<'M' | ssh laptop bash -s "$d" "${NOTE:-1}"
set -e; cd ~/src/$1; source ~/src/bfu-train/.venv/bin/activate; find .new/sim_core .new/pyproject.toml -type f \( -name '*.rs' -o -name '*.toml' -o -name '*.lock' \) -exec perl -pi -e 's/\r$//' {} +
for x in data tournament training pyproject.toml bfu_sim; do [ -e $x ] || cp -R .new/$x .; done
S=$(cd .new && find sim_core pyproject.toml -type f \( -name '*.rs' -o -name '*.toml' -o -name '*.lock' \) | LC_ALL=C sort | xargs shasum | shasum | cut -c1-16); K=~/src/.bfu-sims/$S
if [ ! -d "$K" ]; then echo "building the simulator of this commit ($S)"; W=$(mktemp -d)
  (cd .new; CARGO_TARGET_DIR=~/src/.bfu-sims/target PATH=$HOME/.cargo/bin:$PATH maturin build --release -i "$(which python)" -o "$W" > "$W/log" 2>&1) || { grep "^error" -A6 "$W/log" | head -30; echo "THE SIMULATOR DID NOT BUILD, see laptop:$W/log"; exit 1; }
  python -c "import zipfile,glob,sys; z=zipfile.ZipFile(glob.glob(sys.argv[1]+'/*.whl')[0]); [open(sys.argv[1]+'/'+n.split('/')[-1],'wb').write(z.read(n)) for n in z.namelist() if n.endswith('.so')]" "$W"
  mkdir "$K.$$"; cp "$W"/_sim_core*.so "$K.$$/"; mv "$K.$$" "$K"; fi
for f in "$K"/_sim_core*.so; do cp "$f" bfu_sim/.next.$$; mv bfu_sim/.next.$$ "bfu_sim/$(basename "$f")"; done; rm -rf sim_core; cp -R .new/sim_core .
PYTHONPATH=. python -W ignore -c "
from bfu_sim import _sim_core as s
from allen_bot import fastnet, fastpath, mick_pool as m
ok = s.AllenMick.source_sha256() == m._source_sha256(), fastpath.available(), fastnet.available()
print('Rust Mick, fast paths, fast nets:', *ok, '' if all(ok) else ' <- DO NOT TRAIN HERE, this folder is slow')"
[ "$2" = 0 ] || PYTHONPATH=. python -W ignore -m allen_bot.speedups note
M
echo "$d = $(git rev-parse --short $AT)"; echo "trainings are started with: bfu start PLAN.toml (TOOLS.md); what runs: bfu status"
