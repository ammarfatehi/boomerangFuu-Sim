# Party bots: what each one actually does

Static analysis of `submissions/<owner>/` plus `stats.json` (40 duel rounds per pair). Labels: FACT = read in the
code / weights / stats; ANALYSIS = inference, with confidence. Nothing here was measured by running matches.
New submissions: add a section in the same shape (pipeline, what is clever, what is odd, roast material).

---

## Ian: `Self-play A` (`submissions/ian/ian_bot/agent.py:Bot`, `weights.npz`)

One 1,461-line file, every identifier mangled (`_127`, `_1c6`, `_m2d`). 115 unnamed arrays in the npz, addressed by
number. 868,971 floats in the file; stats.json reports 951,630 "live" params (ANALYSIS, 70%: the live count also
walks the transposed attention views in `_bb`, agent.py:674, and module-level tables, so some arrays count twice).
numpy only. Decoded pipeline:

### Per decision (every 3rd tick)
1. **Obs adapter** (agent.py:1428-1455, `Bot._m29`). The base class `_45` declares `obs_version = 3` (agent.py:1343),
   a private training layout; `Bot` rebuilds it from obs v2: two player blocks in world units, 12 discs x 5
   (stable id, x, y, owner, state), live bounds, broken-prop flags and gate positions from `observe_map`.
   FACT: only opponent slot 0 is copied (agent.py:1439), so the bot is a pure 1v1 specialist; in a free-for-all it
   sees only the nearest enemy.
2. **Map raster** (agent.py:383-400 `_b6`, 7-45 `_127`). `on_round_start` paints walls (inflated by 0.57) and hazards
   (inflated by 0.33) into a 161 x 161 uint8 grid, 0.25 units per cell (bit 1 wall, bit 2 hazard). Everything
   spatial afterwards is a table lookup in this grid: 4 wall rays + 4 hazard rays (1137-1141), a 12-ray fan toward
   the enemy and a line-of-sight strip (617-638), dash-lane probes (1295-1340).
3. **Features** (agent.py:1144-1229 `_130`). 60 hand features in an enemy-aligned frame (146-208), 24 extras,
   one 24-d token per disc with closest-approach time and miss distance from finite-difference velocities
   (1188-1203), one token per map object plus 4 zone walls (1083-1142), own cooldown estimates from flag edges
   (1150), and a 21-entry legality mask (1220-1227).
4. **Policy net** (agent.py:677-693 `_181`):
   - an older, smaller policy kept inside the new one: 3 rounds of 4-head x 16-d attention over 4 tokens, then
     124 -> 176 -> 176 -> 10 (agent.py:123-144); its 10 logits are added to the first 10 actions (689-690).
     ANALYSIS (80%): a previous generation's network, frozen and reused as a prior.
   - 2-head x 12-d attention over discs with a distance bias, and the same over map objects (665-672);
   - 142 -> 96 tanh, a GRU-style gated cell with 64 hidden units (683-687), then 160 -> 96 -> 44 logits:
     21 actions + 10 move directions + 13 aim choices.
   - a sparse hand-listed bonus table: 69 (action, feature) pairs typed into the source (446, 476-487) whose
     weights are replaced by learned ones (`weights[51]`). The two neighbouring tables (442, 450: 134 more pairs)
     are dead code: the weight vector is too short to reach them.
5. **Outcome predictor** (agent.py:603-615 `_53`). 211 -> 128 -> 128 -> 42 sigmoids = two numbers per action; logits
   += 8 x max(0, good - 0.05) - 16 x max(0, bad - 0.05). ANALYSIS (70%): P(kill) and P(death) per action.
6. **RBF memory** (agent.py:653-660 `_7`). 1,844 centres in the 211-d feature space (features + GRU state), a
   per-centre width, 1,844 x 21 action votes, logits += 185 x max(0, vote - 0.24). This block is 431,496 floats =
   49.7% of the file. FACT: de-normalised centres have exact 0/1 values on the binary features and 118 duplicate
   rows, so they are recorded game states, not free parameters. Most centres vote for actions 0-8 (move, slash,
   dash); few for the throws.
7. **Opening book** (agent.py:640-651 `_6e`, 807-825 `_179`). Only on the first decision of a round: a second RBF
   (90 centres over 36 map / line-of-sight features) and a 104 -> 112 -> 64 -> 34 net pick the opening.
8. **Zone and hazard tables** (agent.py:242-282, 585-601, 695-763, 1289-1340). Two extra actions (walk / dash to
   the zone centre) scored from 34 hand features; hazard maps get a 128-entry lookup built from 20 scalars that
   penalises dashes whose lane crosses a pit.
9. **Argmax** over each head (agent.py:601). No sampling: fully deterministic.
10. **Override nets** (agent.py:1371-1377), only when the enemy is close, a disc is near, a hazard is near, or on
    the first decision: `_6f` (221 -> 224 -> 96 -> 68, 17 candidate replacements, 766-782), `_179` (opening), `_165`
    (345 -> 224 -> 96 -> 28, 27 candidates, 953-962). The last one gets 96 "what-if" clearances: 8 directions x 2
    speeds x 3 steps of closest approach to the incoming disc and to the enemy (851-882).
    On hazard maps two more small nets re-aim dashes (1034-1074).
11. **Macro actions** (agent.py:320-358 `_23`). The chosen (action, direction, aim) becomes 3 ticks of controls,
    replayed on the next two ticks (1384-1387). Directions are relative to the enemy (toward, away, strafe,
    diagonals), to the nearest dropped boomerang, or to the zone centre. Aim = 10 fixed angle offsets or 3 lead
    points (two enemy leads and "the incoming boomerang").
12. **Pathfinder** (agent.py:489-584 `_df`, 75-119 `_11`). If the move is "toward the enemy / the boomerang / the
    zone" and the straight line is blocked on the grid, the stick is replaced by a waypoint. The flood fill packs
    the walkable grid into ONE Python integer (`int.from_bytes(np.packbits(...))`, line 84) and expands the
    frontier with `front | (front<<1 | front>>1 | front<<W | front>>W) & floor` (line 90), then walks back and
    string-pulls by binary search (549-555). Gates and broken crates update the grid live (498-529).

### Clever
- The bitboard flood fill (a chess-engine trick on an integer of up to 25,921 bits, in pure Python, inside the 5 ms budget).
- Turning without walking: aim is applied as a stick of length 0.01 (agent.py:352), since facing follows the stick.
- Deciding at 20 Hz: median think time 0.06 ms because two ticks of three only replay the macro (stats: p95 2.2 ms).
- The quick throw is "hold on tick 0, release on tick 1" (action 10, agent.py:347); stats: longest charge 0.07 s.

### Odd
- Half the weights are a lookup of stored situations bolted onto a trained network that already has memory.
- Three generations of the same idea are stacked (old attention policy, new GRU policy, override nets).
- 134 hand-typed rule entries that can never fire; a fallback that invents a 40 x 40 empty arena if
  `on_round_start` was never called (agent.py:1458-1460).
- Stats (4-bot run, 144 rounds): 0 slashes and 0 parries although the slash action exists; 826 throws, 787
  dashes; all 77 kills by boomerang; 59 of 67 deaths by slash, 5 by boomerang, 3 self-squished; standing still 47%
  of the time (the 0.01-stick turns count as idle); max think 4.9 ms against the 5 ms limit.
- The adapter only feeds opponent slot 0 to the network, yet it holds up in free-for-alls.
- Highlight clip (square, free-for-all): 9 throws, 3 boomerang kills (ticks 191, 517, 610), last one standing.

---

## Allen: `allen-bot` (`submissions/allen/allen_bot/mickbot.py:MickBot`)

Scripted, 0 parameters, numpy only, obs v2 + both map hooks. 2,699 lines in 5 files; the decision logic is the 640
lines of `MickBot.act` (mickbot.py:247-773), a first-match-wins list with 44 named exits (`_why`).

### Rule order (mickbot.py docstring 3-12; code 415-773)
1. **Parry / disc dodge** (415-452). Slash can't be back in time -> sidestep off the line, or dash when under 0.2 s.
   Otherwise creep toward the disc pre-aimed and slash when impact is <= 0.13 s away (`parry_t`). Recalled floor
   discs get their own rule: stay off the line disc -> owner (334-352, 444-452).
2. **Sudden-death box, evade, counter, dash handling** (454-610). Step back out of a swing that started from too far
   to reach (488-505); swing back at a dash-slash; dash through or sideways when a body-slam would land before the
   slash is back; hold the slash button through the cooldown so it fires on the first ready tick (583-591).
3. **Kill slash** (636-651). Slash at the position predicted 0.06 s ahead when the target is in sure reach (2.6) or
   in reach (3.6) and can't escape: stunned, dash spent, unarmed, mid-recovery, or dash-locked facing away.
4. **Slam** (657-669). Dash into the target (25-tick stun) only when its own dash is spent, then slash.
5. **Throw** (673-699). Exists, but `throw: bool = False` in the constructor (mickbot.py:69, 97). Stats: 0 throws.
6. **Move** (717-773). Meet or dodge a live swing, close in on a recovering enemy, hold a 4.0 standoff while the
   slash cools, stay out of dash range, slide away from edges, else follow the route.

### Prediction and bookkeeping tricks
- **Hidden cooldowns from visible flags** (256-271, 283-298). A rising `slashing` flag starts a 0.66 s timer for that
  player (0.79 s if the swing ended early = clash); a rising `dashing` flag starts the dash timer; catching a disc
  adds 0.1 s. Every "is it safe to swing" test reads these timers.
- **Quadratic disc prediction** (353-375): `p + v t + 0.5 a t^2` over 36 ticks, using the obs v2 per-tick
  acceleration, so curving and returning discs are predicted, including through Maze portals (359-366).
- **Dash model** (36-40, 812-842): a measured table of distance per tick after a dash press decides whether a dash
  can still reach, and a tick-by-tick two-body check picks the dodge direction.
- **Aim one tick early** (379-408): the lunge follows the previous tick's stick, so `out()` withholds the slash until
  last tick's stick matches, with a tolerance that widens at point-blank range.
- **Portals** (147-162, 190-223, 304-315): a dasher or disc about to enter a portal is mirrored to a "ghost" behind
  the exit so every rule sees the real threat; it also walks through portals when that is shorter.

### Pathing (`zonenav.py`)
1-unit walkable raster; a distance field by repeated 8-neighbour relaxation (zonenav.py:47-65), cached per gate /
crate configuration (131-208). Crates are passable at a cost with a "slash now" hint (271-279), switches are routed
to when a gate blocks the way (280-331), and in sudden death the target becomes the final box, inferred from the
shrinking rectangle (339-357). The direction is then bent away from pits and walls using the 16 obs rays
(mickbot.py:869-886).

### Odd
- Much of the folder is leftover from a neural-net project: `physics.py` (1,255 lines of disc and dash rollouts)
  is used only for `ArenaWalls.circle_cast` line-of-sight; `mapgrid.py` builds 1,730-d egocentric grids "for the
  agent" and is used only to read gate and crate state; `nav.py` contributes one function.
- 25 constructor knobs on one line (mickbot.py:69); 21 comments cite the replay or test run where it died.
- It never throws. Stats (4-bot run, 144 rounds): 48 kills, all slashes; 148 parries and 1,340 slashes (28 per
  kill); 97 deaths: 44 boomerang, 39 slash, 11 water, 2 out of bounds, 1 sudden death; 13% idle; median think
  0.32 ms.
- Highlight clip (square, free-for-all): slashes Chiraag at tick 83, then an 11-second sword duel with Ammar (9
  slashes each) ending in a slash kill at tick 753.

---

## Ammar: `Ammar` (`submissions/ammar/ammar_bot/agent.py:AmmarBot`)

One readable 1,448-line file, numpy only, obs v2 + both map hooks. The docstrings call it an "exact replica of
comp2026/model_r20.py" (revision 20). Four weight files of 995,430 parameters each (16 MB folder).

### Pipeline (per tick, `AmmarBot.act` agent.py:1437-1448)
1. **Feature builder** `_Obs2Extractor.extract` (103-308): 277 -> 301. Zeroes the player-id and disc-tag fields
   (`_ZERO_OBS_INDICES`), then appends 24 derived values: arena size, nearest-enemy distance and facing dots,
   crowding counts, nearest vulnerable enemy, the most dangerous disc (time to closest approach, miss distance,
   closing speed), its own dash / slash cooldown timers (34 / 40 ticks), "orbit" trackers that time how long a
   returning boomerang has circled its owner (60 ticks = charged, 120 = shield) for itself and each opponent,
   tick / 75, and a free-for-all flag.
2. **Network** `_NumpyActorR20.act_deterministic` (558-588): 301 -> 384 (LayerNorm, SiLU) -> residual 384 block ->
   GRU with 320 hidden -> 160 (SiLU) -> 6 outputs: tanh stick x, y and an argmax over 4 modes (move / release,
   charge / recall, dash, slash). One button at most per tick, by construction.
3. **Per-map specialist** (`on_round_start`, 1417-1419): `self._specialists.get(arena_id, self._default_actor)`
   swaps the whole network for rooms, enclosed and maze; every other arena gets the default.
4. **Unstick navigator** `_MazeNavigatorR20.apply` (1005-1098): 0.75-unit grid, cached 8-connected BFS distance
   field (plain Python list queue). It only takes the stick for 24 ticks, when the bot has pushed into a wall for
   3+ ticks or moved < 0.55 in 15 ticks with no line of sight to the enemy.
5. **Combat reflex guard** `_CombatReflexGuardR20.apply` (1165-1330): parries when a disc's closest approach is
   < 1.25 within 0.13 s (one aim tick, then a queued slash), enforces aim-one-tick-before-slash, and normalises the
   stick to full speed. A `melee_reflex` option exists and is off.
6. **Water guard** `_WaterGuardR20.apply` (388-512): pushes the stick away from hazard rays, vetoes slashes whose
   lunge ends in water, and dashes toward the best ray when falling.

### Clever
- The orbit trackers reconstruct charge and shield state that the observation does not expose directly.
- The parry reflex uses the same 0.13 s window Allen's rule list arrived at.
- Single-button action head removes impossible combinations from the policy.

### Odd
- `weights.npz` and `weights_enclosed.npz` are byte-identical (md5 d783882f...): four files, three distinct brains.
  The "enclosed specialist" is the default.
- Three hand-written layers sit between the network and the controller and may each overrule it.
- Stats (144 rounds): 0 throws although two of the four modes are charge and release; all 52 kills are slashes;
  1,235 slashes and 1,614 dashes (11 per round); 100 parries; 88 deaths: 44 slash, 36 boomerang, 4 water despite
  the water guard; one 43.5 s stretch standing still; median think 0.50 ms.
- By map (duels): the three maps with a named specialist are its best three (enclosed first, and that one is the
  default file); the generic brain is weakest on pinball.
- Highlight clip (big raft, free-for-all): slashes Chiraag at tick 82, then 15 seconds of fencing with allen-bot
  (15 slashes to 13) and a slash kill at tick 968.

---

## Chiraag: `Chiraag` (`submissions/chiraag/chiraag_bot/entry.py:Entry`)

14 small readable files, 1,035 lines, numpy only. Only 5 hold live code (`entry`, `agent`, `skills`, `kite`,
`navigation`); two weight files of 134,656 parameters each.

### Pipeline
1. **Mode pick** (entry.py:20-24): on the first tick with a live opponent it checks `obs[35]` (is a second
   opponent alive). Yes -> `free_for_all.npz`, no -> `weights.npz`. Fixed for the round. The free-for-all weights
   also remap disc tags to stable ids (`stable_tags`).
2. **Network** (`agent.py`): raw 277 obs -> linear 128 -> two gated recurrent layers (each one 384 x 128 matrix
   split into candidate / gate / highway; the gates depend on the input only, minGRU style) -> 7 scores. No
   feature engineering at all. First-layer weights lean on the self block and opponent slot 0; slots 1-4 get about a
   tenth of the weight.
3. **Skill choice** (`skills.py` `Pilot.act`): the 7 scores are masked by what is legal (dash 33 ticks and slash
   40 ticks since last use; throw needs the boomerang, range < 10 and a clear wall ray) and the argmax picks one of
   close, evade, rush, dodge, slash, throw, recall.
4. **Hand-written controllers** (`skills.py`, `kite.py`): throw = hold one tick, release the next, aimed with a
   3-iteration lead solve at disc speed 25.6; slash aims for one tick first if the stick is not lined up; evade /
   dodge / recall score 16 ray directions (room, a ~7.0 gap, bounds margin, incoming discs) and take the best.
5. **Route pilot** (`navigation.py`): for close and rush, a 0.25-unit grid packed into one Python int
   (navigation.py:105) and flood-filled with shifts and ORs (132-158), updated for gates, crates and the shrinking
   box. Targets the nearest enemy only.

### Clever
- The network never emits a stick or a button, so it cannot learn a broken motor habit; everything it can choose is
  a competent hand-written routine. Smallest network in the field by a wide margin.
- Separate duel and free-for-all brains for the price of one branch.

### Odd
- The pathfinder is the same construction as Ian's: identical `int.from_bytes(np.packbits(..., bitorder="little")
  .tobytes(), "little")` line (ian agent.py:84, chiraag navigation.py:105), same 0.25 cell, same 11 x 11 snap
  list. ANALYSIS (80%): shared origin (a common snippet or the same assistant); not evidence of copying.
- 8 of 14 files are never imported by the entry point (`skill_bot`, `interface`, `memory`, `history`, `dials`,
  `targets`, `guard`, `layered`): earlier action interfaces left in the folder.
- Stats (144 rounds): the only bot using both weapons, 172 throws and 161 slashes; 102 kills (63 slash, 38
  boomerang, 1 squish); 9 parries; 59 deaths incl. 3 self-kills (2 explosions, 1 squished); 26% idle; think median
  0.21 ms but p99 3.6 ms, the slowest tail of the four.
- Highlight clip (rooms, free-for-all): three slash kills, allen-bot (118), Self-play A (314), Ammar (598).

---

## Head to head (for the comparison scene)
| | allen-bot | Ammar | Self-play A | Chiraag |
|---|---|---|---|---|
| Brain | rules, 0 params | 995k GRU x 4 files | 952k attention + GRU + memory bank | 135k gated net x 2 files |
| Network outputs | n/a | stick + 1 of 4 buttons | 1 of 23 macro moves | 1 of 7 skills |
| Hand-written part | everything | 3 guards after the net | features, bonus table, pathfinder | every controller, pathfinder |
| Map use | 1-unit distance field | 0.75-unit BFS, unstick only | 0.25-unit bitboard flood fill | 0.25-unit bitboard flood fill |
| Weapon | sword only | sword only | boomerang only | both |
| Reads like | a lab notebook | a release branch | a ransom note | a tidy repo with a junk drawer |

Duel results form a cycle at the top: each of Self-play A, Chiraag and Ammar beats one of the other two.
