# allen-bot architecture review

Private to `policy/allen/rl`. Each section: **what we do**, **why**, **what we gave up**, **how we'd know it's wrong**.
Decisions are cross-referenced to `DESIGN_LOG.md` (Dn). Experiment results are in the "Iteration log" at the end.

---

## 0. The problem, as the rules define it

| Fact | Source | Consequence |
|---|---|---|
| Bot sees only the stock 179-float obs | `training/README.md` (main) | No custom features at play time; everything else must be inferred (memory) |
| `< 5 ms` mean and p95 per `act()` on CPU | `scripts/validate_agent.py` | Network must be small; no per-step rollouts/search |
| 6-player free-for-all, 60 Hz, ≤ 75 s rounds, sudden death from 45 s | `data/game_constants.json` | Long episodes (≤ 4500 ticks), 5 opponents, non-stationary |
| Tournament score = 3·wins + 1·kills | `train_ppo.py` eval metric | A kill is worth ~1/3 of a win: survive first, kill second |
| Custom Python agent may keep state (`reset()`) | README §4 | Recurrent policy (LSTM) and action-repeat are legal |

Everything below follows from these five rows.

---

## 1. Training platform: PufferLib PPO in WSL2 (D1, D15)

**What.** PufferLib 3.0 `PuffeRL` (PPO + GAE/V-trace style advantage), driven by our own loop in
`train_puffer.py`, running in WSL2 Ubuntu 24.04 on the RTX 3080.

**Why.**
- The sim is a fast batched Rust core (`VecSimCore`); PufferLib is built around a native, already-vectorized env that
  fills flat numpy buffers, which is exactly what `VecSimCore` produces. There is no emulation layer and no per-agent dicts.
- PufferLib refuses to build on Windows (`Unsupported system: Windows`), and WSL2 gives Linux + CUDA on the same GPU.
- We write our own outer loop instead of `pufferl.train(env_name)` so that we control reward-shaping annealing,
  the eval cadence and checkpointing, and avoid PufferLib's config-file/registry plumbing.

**Gave up.** The shared `training/train_ppo.py` already has a PFSP league and the submission exporters; we will have to
port the export step (Section 9).

**PufferLib 3.0 quirks we work around** (found by reading `pufferl.py`):
1. **Masks are ignored** ("Note: We are not yet handling masks"). Dead learner seats would otherwise be trained as
   if alive. We feed them zero obs, zero reward and `terminal=True` *every* dead tick, so their advantage is about 0 and no
   return leaks across the death boundary. Cost: wasted rows (see 3.4).
2. **Truncations are ignored** in the stored terminals. We mark round-end as terminal, which is correct here because the
   round really ends (sudden death guarantees it).
3. **Rewards are clamped to [-1, 1]** per step. Our largest single event is win (+1). A kill and a win on the same
   decision clips by 0.35; that's rare and acceptable.
4. **`vecenv.agents_per_batch`** (not the `agent_per_batch` property) is read for LSTM slots, so we set it explicitly.
5. **The Utilization thread never stops**, so the process hangs after training. We stop it and `os._exit`.
6. **The LSTM state is not reset at episode boundaries** in either rollout or training. It's consistent between the two, and
   the obs after a reset (spawn) is distinctive, so the LSTM can learn to "notice" a new round.

---

## 2. Match layout: 3 learner seats + 3 opponents per match (D16)

**What.** Each of `N` matches has seats 0–2 driven by the learning policy, and seats 3–5 by opponents redrawn every match:
60% aimbot (skill uniform over 4 buckets in [0.3, 1.0]), 20% Rust chaser, 20% Rust spammer.

**Why.**
- **Sample efficiency**: 3 learner seats per match triples the data per sim step compared with 1, and the sim is the most expensive part of a tick.
- **Not pure self-play**: the learner seats do fight each other (it's FFA), which gives some self-play pressure, but half of
  every lobby is *fixed* opponents. Pure self-play is known to collapse quietly (win rate pinned at 50% while real skill
  drops; DESIGN_LOG research notes). Fixed opponents act as an anchor.
- **Aimbots as the main opponent** because they punish exactly what the tournament punishes: standing in a disc's path,
  walking into slash range, and missing parries. The skill spread gives an automatic curriculum: weak aimbots are
  beatable early, and strong ones keep pressure on later.

**Gave up.** 3 learners vs 3 bots is not the tournament composition (you vs 5 others). Learner seats can also "team up"
implicitly, since they share weights and tend to ignore each other. **Check:** eval is always 1 learner vs 5 opponents (Section 8).

**Next step (planned).** Add frozen past snapshots of our own policy as a fourth opponent type (PFSP-style), once
the policy beats the aimbots.

---

## 3. Time: action-repeat 2, γ = 0.998 (D13 revisited)

**What.** One policy decision is held for 2 sim ticks (30 decisions/s). γ = 0.998 per decision, GAE λ = 0.95.

**Why: credit assignment is the central difficulty.**
- At 60 decisions/s with γ = 0.995 the effective horizon is 1/(1−γ) = 200 ticks ≈ 3.3 s. A round lasts 30–75 s, so the
  **win reward would be discounted to about 0** for almost every decision (0.995^3600 ≈ 1e-8). The policy would optimize
  only short-term shaping and kills.
- Action-repeat 2 halves the number of decisions per second, and γ = 0.998 gives a horizon of about 500 decisions ≈ 16.7 s.
  Together that's roughly 5× more look-ahead per real second.
- Reaction latency becomes ≤ 33 ms. From the speed table in DESIGN_LOG: a max-charge disc crossing the dodge-relevant zone
  gives about 180 ms of warning, which is about 5 decisions. Walking out takes about 110 ms and dashing about 30 ms, so it's still feasible.
- The tournament agent can apply the same action-repeat (it's stateful), so train and test match.

**Gave up.** Some precision: parries that need a single-tick-exact slash, and 60 Hz micro-dodges.
**Check:** compare frame-skip 1 vs 2 at equal wall-clock (iteration log). If parry rate or deaths-to-disc are worse at
skip 2, revisit.

### 3.1 Shaping applied per decision, not per tick
Sparse events are summed over the repeated ticks. The potential-based term is applied once per decision as
γ·Φ(s_end) − Φ(s_start), so it telescopes exactly at the decision granularity PPO sees. Per-tick shaping with a
per-decision γ would not be a proper potential difference.

### 3.4 Dead-seat rows
With 3 learner seats, a seat that dies early sits idle for the rest of the round. These rows are terminal-every-tick
with zero reward, so they cost GPU but carry no gradient signal. In random play that's roughly 40–60% of rows.
**Improvement candidate:** patch PuffeRL to apply masks, or swap a dead learner seat to "spectator" and stop counting it.

---

## 4. Observation: the stock 179 floats, nothing else (D3–D12 superseded by the constraint)

**What.** The policy consumes exactly the vector the tournament provides.

**Why.** Anything else would make the trained policy unusable at submission. The richer inputs we designed (grid,
opponent tells, disc state, timers) are not available. The LSTM is how we recover some of them:

| Wanted input | How the LSTM can infer it from the 179 floats over time |
|---|---|
| Opponent facing | Recent velocity direction (you face where you move) |
| Opponent charging a throw | Opponent suddenly stops (`charge_move_speed_multiplier = 0`) while holding a disc |
| Disc owner | The disc appears next to a player who just lost `has_boomerang` |
| Disc on floor vs flying | Speed about 0 vs > 5.7 (directly visible) |
| Time / sudden death | `zone_radius_norm` starts shrinking at 45 s |

**Gave up.** The grid map (D5, D9). Rays (16 × wall/hazard) are the only map information. Arena identity is not given.
**Check:** death breakdown. If hazard deaths stay high after training, the rays are too coarse, and the fix belongs on `main`
for everyone (a richer shared obs contract), not here.

---

## 5. Action space: MultiDiscrete [17, 2, 2, 2] (D14)

**What.** The stick is 16 directions or no-move. Throw-hold, dash and slash are on/off.

**Why.**
- The buttons are binary in the sim (`>= 0.5`), so a Gaussian over them is wasted capacity and gives a noisy gradient.
- The stick sets movement **and** aim (one-stick game). 16 directions are 22.5° apart: at 15 units that's at most ~2.9 units of
  lateral error, which is wider than a player (1 unit). **This is the most likely precision bottleneck for long throws.**
- Categorical policies in PPO explore well (entropy is meaningful) and don't saturate the way tanh-Gaussians do.

**Gave up.** Fine aim and walk speed. **Check:** throw hit rate vs distance. **Planned:** 32 directions, or a
second "fine-aim" offset head (e.g. ±11.25°/0) that only matters while charging.

---

## 6. Network: entity encoders → MLP trunk → LSTM(256) → heads (`policy.py`)

```
self(15) + rays/zone(33) ──MLP 128──────────────────────────┐
opponents 5×7 ──shared MLP 64──► masked mean+max (128) ─────┤
                 └─ nearest 2 slots, raw embeddings (128) ──┤
discs 12×7 ─────shared MLP 64──► masked mean+max (128) ─────┼─► MLP 256 ─► LSTM 256 ─► 4 logit heads + value
                 └─ nearest 3 slots, raw embeddings (192) ──┘
```

**Why each piece**
- **Shared per-entity MLP.** Opponent/disc slots are the same kind of thing in different positions. A flat MLP must learn
  "incoming disc" separately for each of 12 slots, while a shared encoder learns it once and applies it everywhere: 12× less
  data per concept, and it generalizes to slot positions rarely seen filled (e.g. 9+ discs).
- **Masked mean + max pooling.** This gives an order-free summary. Max answers "is there *any* threatening disc"; mean answers "how
  crowded/dangerous is it overall". Masking prevents zero-padding from looking like a disc at my feet.
- **Plus the nearest slots, un-pooled.** Pooling throws away identity. Slots are sorted by distance, so slot 0 is "the closest
  thing", and that's the one that kills you. Keeping the nearest 2 opponents and 3 discs as explicit features lets the
  policy act on them precisely.
- **Books block ignored**: power-ups are off (D2).
- **LSTM 256.** Needed for the inference table in Section 4, and for velocity/acceleration estimates of things that turn.
  BPTT horizon 64 decisions ≈ 4.3 s of memory during training, which is longer than any throw-charge or dash cycle.
- **Orthogonal init, small (0.01) actor-head init.** Standard PPO practice: the initial policy is near-uniform, so early
  exploration isn't biased.
- **Size:** about 0.5 M params. A CPU forward pass is well under 1 ms, leaving most of the 5 ms budget free.

**Gave up.** Attention over entities (a transformer) would model interactions ("disc X is heading at opponent Y") but costs
more CPU and data. **Check:** if the policy plateaus below the aimbots, try 1 layer of self-attention over
{me, opponents, discs}.

**Asymmetric critic (planned, high value).** The critic is only used in training, so it may see **privileged state**:
opponent facing, charging, cooldowns, disc owner/state, the full map, etc. Better value estimates make for lower-variance
advantages, without changing what the actor needs at play time. This is the standard fix for partial observability.

---

## 7. Reward (D17, `reward.py`)

**Sparse (per tick, summed per decision):** win +1, kill +0.35, death −0.35, parry +0.10, avoidable death
(hazard / sudden-death / self) −0.15 extra.

- **Win:kill ≈ 3:1** matches the tournament score (3·W + K). Kill and death are symmetric, so trading 1-for-1 is neutral,
  which is correct in FFA, where a trade helps the other 4 players.
- **Parry +0.1** is a small nudge toward the highest-skill defensive move. It's small so the bot doesn't farm parries
  instead of winning.
- **Avoidable-death penalty** because hazard/zone deaths are pure mistakes, with no opponent skill involved.

**Dense, potential-based:** Φ = −0.30·danger − 0.10·hazard − 0.10·zone + 0.05·armed + 0.05·aim, with
r_shape = γΦ(s′) − Φ(s). Ng et al. 1999 prove this leaves the optimal policy unchanged. It only reshapes *when* the
credit arrives:
- **danger**: the closest incoming enemy lethal disc, by how soon and how close it passes. Each tick you're about to be
  hit, you feel it, instead of only at the death 5 s later.
- **armed**: holding a disc is a precondition for both offense and parry.
- **hazard / zone**: proximity to the things that kill you for free.
- **aim**: facing the nearest enemy while armed, which bootstraps aiming.
- **Φ := 0 on dead seats.** Bug caught in testing: zero obs read as "touching a hazard" and paid +0.1/tick after death.

**Annealed to 0 over the first 60% of training,** so the final policy optimizes the true objective even if Φ is
imperfect (shaping is exactly neutral only with the same γ and a fixed Φ).

**Check:** if `train/win` rises while shaping > 0 but drops as shaping → 0, the shaping was carrying it: slow the anneal.

**RESULT (v2, 2026-12-13): the check fired.** vs chasers 21.6% (12M, shaping 0.5) -> 17.9% (16M, 0.33) -> 14.4% (20M, 0.17)
-> **6.1% (24M, 0.0)**. Potential shaping is policy-invariant only in the limit (exact value function, infinite data); in
practice the danger/hazard potentials are carrying defensive behaviour the sparse reward alone can't yet teach.
**Revised decision: keep shaping at a floor (0.5) instead of annealing to 0** (`--shaping-floor`). The theory says that's
safe: the potential term never changes which policy is optimal; it only densifies the signal.

---

## 8. Evaluation protocol

Every 4M decisions: **1 learner seat vs 5 opponents**, 48 matches each, of (a) skill-1.0 aimbots and (b) Rust chasers.
Shaping is off and actions are sampled (not argmax, since stochasticity is part of the policy, and argmax LSTM policies can
lock up).

- **Metric: win rate per seat; chance = 1/6 ≈ 16.7%.** This is the tournament situation (alone vs 5).
- `best.pt` is selected on the aimbot win rate (the harder opponent).
- Training-time `train/win` is "any of the 3 learner seats won" (chance 50%). It's useful for trend only.

---

## 9. Submission path (DONE: passes `scripts/validate_agent.py`)

The tournament agent will be a custom Python class: numpy LSTM forward (no torch dependency), its own action-repeat
(hold each decision 2 ticks), and decoding of MultiDiscrete into the 5-float action. Validate with
`scripts/validate_agent.py --agent allen_bot/submission.py:AllenBot --with-env`.

**Status (2026-12-13):** PASS on all 5 checks (interface, stress, determinism, CPU latency, live env). **Shipped weights:
v3 @ 32M, greedy** (see iteration log). Initially shipped v2/best.pt. Latency mean 0.36 ms, **p95 1.03 ms**, max 1.6 ms (budget 5 ms). Torch parity: max |logit diff| 3e-6.
Perf bugs fixed on the way: `np.sqrt(2.0)` float64 scalar upcast all activations to float64 under NumPy 2 (3.5x slower);
pre-transposed contiguous weights; fused LSTM matmul; BLAS pinned to 1 thread. Determinism: the RNG is re-seeded on `reset()`.

---

## 10. Risks / open items, ranked

1. **Win signal still weak**: even at a ~500-decision horizon, the end-of-round win is far off in a 75 s round. Mitigation:
   shaping + kill rewards carry the early learning. Watch whether wins improve after the anneal.
2. **Aim precision** (16 directions). See Section 5.
3. **Dead-row waste** (Section 3.4).
4. **Seat 0–2 composition differs from the tournament**. Eval covers this; consider 2 learner seats later.
5. **No self-play pool yet**, so the policy may overfit to the aimbot style.

---

## Iteration log

(Filled in as runs finish: config, result, what we learned, what changed.)

**Infra findings (2026-12-13)**
- Env throughput (128 matches x 3 learner seats, frame-skip 1 profile): 7.1 ms/tick = aimbot 2.7 + sim 2.1 + reward 1.6 ->
  54k agent-steps/s; with PPO on the 3080: ~20k decisions/s (frame-skip 2).
- Dead-seat rows: **32%** of rows when learners play like a 0.6-skill aimbot. Wasted compute only (zero advantage).
- torch threads 16 -> 2 for per-tick inference: 7.3 -> 4.8 ms/tick.

**v1: PPO from scratch** (lr 3e-4, ent 0.01, 128 envs, skip 2, gamma 0.998)
- 4M decisions: eval 1-vs-5 win/seat 0.0% vs aimbots, 3.9% vs chasers (chance 16.7%); kills/seat vs chaser 0.04 -> 0.41.
- 6M: train win (any of 3 seats) 6.5% (chance 50%). Entropy 4.74 / max 4.91, approx-KL ~0.001: **updates too timid**.
- -> v1b: lr 1e-3, ent 0.003.

**BC v1** (3000 decisions x 192 rows of aimbot-skill-1 demos, 6 epochs)
- Teacher: 65% any-of-3 win. Student: stick acc 31%, throw 88%; slash/dash 'accuracy' ~99% is just predicting no-press.
- Eval: 1.8% vs aimbots, 0% vs chasers. **Underfit, and rare presses ignored.**
- -> BC v2: 2x data, 20 epochs, cosine LR, class-weighted button CE (clip 20x), press-recall metric.

**v1b: PPO from scratch, lr 1e-3, ent 0.003**
- 4M: train win 7.7% (v1: 4.5%), vs chaser 5.2% (v1: 3.9%), entropy 4.47 (v1: 4.76). Bigger steps help -> v1 stopped at ~9M.
- v1 final seen (8M): 0% vs aimbots, 11.1% vs chasers.

**BC v2** (6000 decisions, 20 epochs, weighted buttons): stick acc 66%, press recall throw .97 / dash .94.
- Eval sampled: 0% aimbot / 4.8% chaser; greedy: 1.7% / 7.7%. (~100 episodes per eval => +-4% noise.)

**Teacher ceiling through OUR action space** (`eval_teacher.py`, discretized aimbot, 1 vs 5):
| decision rate | vs aimbots | vs chasers |
|---|---|---|
| 60 Hz (skip 1) | 14% | 24% |
| 30 Hz (skip 2) | **23%** | **31%** |
- The 16-direction / 30 Hz action space is **not** the bottleneck (it even helps: held actions smooth the aimbot's jitter).
- So the BC student (2% / 8%) fails to copy a memoryless, obs-only teacher => **distribution shift** (compounding errors
  in states the teacher never visits). Fix: **DAgger** - student drives (teacher share beta 0.5 -> 0.06), the teacher labels
  every visited state, aggregate the newest 4 datasets, fine-tune. (`bc.py --init runs/bc2/bc.pt --dagger-iters 4`)


**v1b final (stopped at 12M):** 0% vs aimbots, 8.8% vs chasers. PPO-from-scratch is the slowest path.

**v2: BC v2 -> PPO** (critic warm-up 20 epochs, lr 3e-4, ent 0.003)
- 4M: 0% / 1.9% (sampled). 8M: 0% aimbots, **15.7% vs chasers** (about chance), kills/seat 0.61, train win 10.7%. Best so far at equal steps.

**DAgger** (4 iters from BC v2, teacher share 0.5 -> 0.06): student-driven lobbies won 43% -> 32% -> 30% -> 29% (stable).
- Eval: 0% vs aimbots, ~10% vs chasers (sampled and greedy agree). Stick acc 63%.

**Observability test: teacher with a FIXED arena size** (the obs never says how big the arena is; positions are normalized
by arena w/h): aimbots 23% -> 13%, chasers 31% -> 35%. Arena scale matters somewhat vs aimbots, but it doesn't explain
a 0% student. (The LSTM can in principle recover scale: player velocity is in absolute units, and normalized position change / velocity = 1/width.)

**Diagnosis:** student kills/seat (0.29-0.31) ~ teacher (0.34), but student wins ~0. **Offense imitated, defense not.**
Parry and dodge are rare, timing-critical events (0.18 s window); imitation under-weights them. PPO's survival-heavy reward
(death -0.35, danger potential) targets exactly that. => **v3: DAgger -> PPO, 60M.** v1b stopped.

**v2 trajectory (BC -> PPO):** vs chasers 1.9% (4M) -> 15.7% (8M) -> **21.6% (12M, best.pt)** -> 17.9 -> 14.4 -> 6.1% (24M, shaping 0).
Stopped at 24M. => shaping floor (see Section 7).

**v3 (DAgger -> PPO), 60M:** 4M 7% / 8M 8% / **12M 18.1% vs chasers, train win 22.8%, kills 1.57** (best training
numbers so far).

**v4 (launched):** init v2/best.pt, shaping fixed 0.5, **30% of opponent seats = frozen past snapshots** (pool of 8,
recency-weighted, a new snapshot every 4M), critic warm-up 10 epochs.

**Head-to-head eval** (`league_eval.py`, 128 matches/opponent, 1 seat vs 5, 95% CI; chance 16.7%):

| checkpoint | vs aimbots (s / greedy) | vs chasers (s / greedy) | kills/seat vs chaser |
|---|---|---|---|
| v2 best (12M) | 3.4 / 2.7% | **10.0** / 11.6% | 0.56 |
| v3 @ 20M | 4.4 / 6.7% | 19.6 / 19.2% | 0.89 |
| **v3 @ ~30M** | **7.1** / 5.3% | **24.3 ±4.7** / 22.3% | **1.06** |
| v4 (v2 + floor + self-play) @ 16M | 3.3 / 3.4% | 11.2 / 13.4% | 0.57 |
| v5 (v3 + floor + self-play) @ 8M | 2.6 / 3.9% | 17.5 / 14.8% | 0.83 |

Lessons:
1. **Small evals lied.** v2's "21.6%" (n=125) is really 10% (n=311). Ship decisions must use league_eval.
2. **Init quality matters more than shaping schedule.** The DAgger-initialized v3 survived shaping annealing to ~0
   (improving the whole way), while the BC-initialized v2 collapsed. The shaping-floor fix was treating a symptom.
3. **Self-play pool (30%) + fixed shaping hurt so far** (v4 < its init, v5 < its init). Past-self opponents are
   currently weaker/more erratic than the scripted mix, so they dilute pressure. Revisit once the policy beats the scripted bots.
-> v4, v5 stopped; v3 continues as the main line.

**v3 later checkpoints** (league_eval, greedy): 32M **10.9% vs aimbots / 24.4% vs chasers** (k/seat 1.15);
36M 5.0-8.8% / 17.3-20.2%; 40M (training eval) 1.8% / 19.8%. Plateau with oscillation once shaping hits 0 -> pick by eval, not recency.

**SHIPPED: v3 @ 32M, greedy** -> `allen_bot/weights.npz`, `AllenBot(greedy=True)`.
- Official validator: PASS, p95 0.76 ms.
- End-to-end check (`eval_submission.py`, the actual numpy bot, one instance per match, own action-repeat, 1 vs 5):
  **8.1% vs aimbots (0.56 kills), 25.0% vs chasers (1.20 kills)**, matching the torch evals. Chance = 16.7%.
- vs the first ship (v2 best: 3.4% / 10.0%): ~2.5x on both.

**v6: aimbot-focused fine-tune of v3@32M** (80% aimbots at skill 0.6-1.0, lr 1.5e-4, shaping floor 0.1, 20M):
| checkpoint | vs aimbots (s / g) | vs chasers (s / g) |
|---|---|---|
| shipped v3@32M | 9.0 / **10.9%** | 19.3 / **24.4%** |
| v6 best | 5.6 / 7.3% | 19.8 / 19.5% |
| v6 final | **11.3** / 9.7% | 19.6 / 19.1% |
No significant gain (all within the 95% CIs). Shipped stays. Changing the opponent mix doesn't move the aimbot gap, so the next
levers are aim precision (32 directions) and value quality (asymmetric critic), not curriculum.

### Where we stand / next levers (ranked)
1. **Beat aimbots** (8% vs 16.7% chance). They parry instantly and lead-aim. Candidates: train with a higher aimbot share and
   skill (curriculum toward skill 1.0); 32 stick directions (aim precision, Section 5).
2. **Plateau after shaping=0.** Lower LR late (we run cosine over 60M) and/or keep a small floor (0.1) on the DAgger line.
3. **Asymmetric critic** with privileged state (explained variance fell to ~0.4-0.5 as play diversified). Needs a batched
   raw-state API from the sim (shared infra -> `main`).
4. **Self-play pool**: revisit once we beat the scripted bots (premature now; see lessons).
5. Dead-row waste (32%): patch PuffeRL masks for ~1.4x throughput.

---

**v2 pipeline — Steps 1–3 built & 2M smoke run (2026-12-14, D24–D26, D30–D31)**
- **Step 1 (Own CleanRL PPO loop, `allen_bot/train_ppo.py`, `env.py`, `aimbot.py`, `reward.py`):**
  - Switched `AllenVecEnv` default to **obs v2 (269 floats, human-visible only)**; `AimBot` and `reward.potential` support both v1 and v2 (`AllenVecEnv` tracks visible dashing/slashing rising edges for AimBot cooldowns on v2). Shipped v1 submission (`allen_bot/submission.py` + `weights.npz`) kept intact and re-validated (`PASS`, p95 0.67 ms).
  - Replaced PuffeRL with CleanRL-style PPO: masked GAE + active-row-only minibatches (dead rows verified to contribute exact 0 gradient and never leak across death/reset boundaries), separate actor & critic encoders/optimizers (`update_epochs=4` actor, `critic_extra_epochs=2` → 6 critic epochs without perturbing actor), adaptive actor LR targeting Schulman k3 `approx_kl ≈ 0.01` (`[0.5x, 2.0x]` deadband, 1.5x factor), `ent=0.001`, `gamma=0.998`, `frame_skip=2`.
- **Step 2 (No LSTM: MLP + 4-frame stack + engineered features, `allen_bot/features.py`, `policy.py`):**
  - Pure-numpy `FeatureExtractor` (shared by training and submission): 4-frame self stack (`4×13`), `player_id`-aligned 4-frame opponent history + tracked cooldown/elapsed timers + spatial/aim features, `disc_tag`-aligned 4-frame disc history + lethality/spatial features. Eliminates slot-permutation jitter when nearest-first sorting swaps slots.
  - Separate entity-MLP encoders for actor & critic (`EntityEncoder` mean+max pool + nearest 2 opponents / 3 discs → trunk MLP 256→256).
- **Step 3 (Pure-numpy disc & dash physics preprocessing, `allen_bot/physics.py`, `test_physics.py`):**
  - Precompiles `map_info["solid_walls"]` (`obb`, `polygon`, `circle`) into `ArenaWalls` with vectorized `circle_cast` matching `sim_core/src/geom.rs`.
  - Disc rollout (30 ticks = 0.50 s) using exact `sim_core` constants (`DT=0.016666`, `DISC_DRAG=2.8`, restitution `0.8`, interactive wall `0.8×` damping, post-bounce Throwing re-acceleration vs Freeform coasting, Returning `EaseIn` inferred from obs v2 `ax, ay`) → 8 per-disc features (`t_ca`, `miss_dist`, `will_hit_me`, `wall_hit`, `t_wall`, `post_bounce_threat`, closest-approach `dx, dy`).
  - Dash rollout (13 ticks = 0.20 s) using exact `DASH_FORCE`, `PLAYER_DRAG=11.0`, speed-LUT timer inference, and 2-level wall slide/corner collision → 4 self + 6 per-opponent features (`end_dx, end_dy`, `t_rem`, `t_ca`, `miss_dist`, `wall_hit`).
  - Total feature dim: **770** (106 self/env/stack/phys + 5×44 opponents + 12×37 discs).
  - **Sim parity (`test_physics.py` vs real `SimCore`):**
    - Dash open-space: `end_err = 0.0000 pd` (both known elapsed & speed LUT), `miss_err = 0.0000 pd`.
    - Dash into wall + corner slide: `wall_hit = True`, `end_err = 0.0163 pd`.
    - Disc wall-bounce: `pred_hit = True`, `t_wall` `0.122 s` vs `0.133 s` (`0.011 s` err), `pre_max_err = 0.000 pd`, `post_mean_err = 0.147 pd`, `miss` `1.235` vs `1.235 pd`.
    - Disc returning (12 ticks): `mean_err = 0.062 pd`.
  - **CPU latency:** `FeatureExtractor` (`M=1`) mean `0.40–0.57 ms` (p95 `0.61–0.74 ms`); worst-arena physics (`rooftop_aircon`, 622 segs / 563 cirs, 4 discs + 1 dash) mean `1.86–1.95 ms` (p95 `2.58–2.90 ms`) — safely inside the `< 5 ms` submission budget.
- **2M-decision smoke run in WSL2 (RTX 3080, `runs/v2_smoke_2m`, from scratch — no BC/DAgger init):**
  - Config: `128 envs × 3 seats`, `num_steps=128`, `minibatch=4096`, `update_epochs=4` (`critic=6`), `lr=3e-4` (adaptive, `target_kl=0.01`), `critic_lr=5e-4`, `ent=0.001`, `gamma=0.998`, `frame_skip=2`, `shaping 1.0 → 0.2`.
  - Throughput: `~9.4k dec/s` pure training (`collect ~4.3–4.9 s + update ~0.33 s` per 49k decisions); 41 updates = `2,015,232` decisions in 9m39s wall-clock (including 2 full 48-env evals).
  - Trajectory:
    | Step | `alive_frac` | `approx_kl` | `lr` | `entropy` | `EV` | `train/win` | `train/ret` | `vs chaser` (s / g) | `vs aimbot` k/seat (s / g) |
    |---|---:|---:|---:|---:|---:|---:|---:|---|---|
    | 49k (u1) | 0.807 | 0.0024 | 4.5e-4 | 4.91 | 0.53 | 0.0% | -0.350 | — | — |
    | 491k (u10) | 0.125 | 0.0065 | 1.5e-3 | 4.83 | 0.67 | 3.1% | -0.398 | — | — |
    | 1.03M (u21) | 0.168 | 0.0129 | 1.5e-3 | 4.73 | 0.76 | 3.4% | -0.418 | 2.7% / 2.0% (k 0.36 / 0.16) | 0.07 / 0.10 |
    | 2.02M (u41) | **0.286** | **0.0123** | 1.5e-3 | **4.54** | **0.72** | 3.3% | **-0.374** | **4.5% / 6.3%** (k 0.31 / 0.41) | 0.08 / **0.13** |
  - Takeaways:
    1. **Clearly learns from scratch:** chaser win rate climbs `2.0% → 6.3%` greedy (`2.7% → 4.5%` sampled), greedy kills/seat `0.16 → 0.41`, learner `alive_frac` doubles `0.125 → 0.286`, already outpacing PuffeRL v1 (`3.9% @ 4M`) and v1b (`5.2% @ 4M`) in half the decisions.
    2. **Adaptive-KL LR & extra critic epochs work as designed:** LR quickly climbed `3e-4 → 1.5e-3` and locked `approx_kl` right around `0.010–0.013`; explained variance stayed high at `0.72–0.78`.
    3. **Next (Steps 5–7):** privileged critic warm-started across runs, D29 reward shaping, then DAgger warm-start on the new 770-dim MLP before full PPO training.

**v2 pipeline — Steps 5–7: Privileged Critic, D29 Rewards, & Obs v2 DAgger Warm Start (2026-12-14, D29, D32)**
- **Step 5 (Privileged training-only critic + long-lived warm-start, `privileged.py`, `policy.py`, `train_ppo.py`, `test_privileged.py`):**
  - Built 239-dim pure-numpy `PrivilegedTracker` (training-only, never imported by submissions; `1.00–1.36 ms/call` for 192 agents): exact 60 Hz cooldowns/timers & round stats for all 6 seats, opponent bot-types + continuous aimbot skill, every opponent's 16-ray wall/hazard clearances, exact round clock (`tick / 4500`, sudden-death countdown), arena geometry metadata, current `shaping_scale` + `Phi(s)`, and per-disc threat to *other* alive players.
  - `PrivilegedObsV2Encoder` fuses actor's 770 features with the 239 privileged features inside separate critic encoders; actor remains strictly isolated (`0.0` diff under extreme `priv` perturbations). Long-lived critic saved/warm-started via `--critic-init` / `--critic-out` (`critic.pt` bundle with weights + Adam state). Verified `EV > 0.92` on hidden-only value targets and zero dead-row gradient leakage.
- **Step 6 (D29 reward shaping, `reward.py`, `env.py`, `test_reward.py`):**
  - `death = -0.50` (was `-0.35`), extra `unarmed_death = -0.15` when dying without a boomerang, `parry = +0.10 * shaping_scale` (fades with shaping), `throw_cost = -0.03` per Rust `STAT_THROWS`, `w_armed = 0.15` (was `0.05`). Added per-episode `throws`, `parries`, and `unarmed_death_frac` telemetry.
- **Step 7 (Obs v2 DAgger warm start from `AimBot`, `bc.py`, `runs/dagger_v2` in WSL2 on RTX 3080):**
  - Adapted `bc.py` to obs v2 770-dim MLP+stack+physics actor (no LSTM / no PufferLib): teacher uses raw 269-float obs v2 + exact 60 Hz learner cooldown readiness; collects strictly alive rows; rare-press class weighting on throw/dash/slash.
  - Run: initial BC `4000 × 192` (`523,752` alive rows, 20 epochs) + 4 DAgger iters (`2500 × 192`, `β = 0.5 → 0.25 → 0.125 → 0.0625`, 10 epochs each, newest 4 datasets aggregated). Total wall-clock: `540 s` (`9.0 min`).
  - Final DAgger metrics: loss `0.970`, stick acc **`72.8%`** (v1 LSTM DAgger was `63%`), throw `91.3%` (recall `94%`), dash `99.5%` (recall `99%`), slash `99.9%` (recall `100%`). Driver win (any of 3): `50.5% → 44.0% → 46.2% → 35.6%` (v1 LSTM was `43% → 32% → 30% → 29%`).
  - **DAgger 1-vs-5 eval (ZERO PPO steps yet; chance 16.7%):**
    - vs skill-1.0 aimbots: **`8.2%` sampled** (0.39 k/seat, n=61) / **`5.6%` greedy** (0.48 k/seat, n=54) — v1 LSTM DAgger was `0.0%`!
    - vs Rust chasers: **`25.9%` sampled** (0.76 k/seat, n=108) / **`20.0%` greedy** (0.58 k/seat, n=100) — v1 LSTM DAgger was `~10%`!
- **Pure-numpy v2 submission pre-built (`submission_v2.py`, `test_submission_v2.py`, `league_eval_v2.py`):**
  - `AllenBotV2` (`obs_version = 2`, `on_round_start(map_info)`, actor-only `.npz` export excluding privileged critic): `max |logit diff| = 4.02e-9` vs torch, decision-tick CPU latency with wall physics `mean = 1.95–2.34 ms`, `p95 = 3.03–3.11 ms` (`< 5 ms` budget).



**SHIPPED v2 (2026-12-14): `runs/ppo_v2_50m/best.pt`** → `allen_bot/weights_v2.npz`, `allen_bot/submission_v2.py:AllenBotV2`
(obs v2, MLP + 4-frame stack + physics features, privileged critic, D29 rewards, DAgger warm start). League eval, n=200 per cell, 1 vs 5:
| checkpoint | aimbots (s / g) | chasers (s / g) |
|---|---|---|
| 16M | 18.5 / 22.0% | 36.0 / 42.5% |
| 32M | 18.5 / 19.0% | 29.0 / 37.0% |
| 40M | 21.0 / 23.5% | 36.5 / 37.0% |
| final 50M | 21.5 / 21.5% | 41.0 / 37.5% |
| **best (shipped, greedy)** | 22.4 / **24.0%** ±5.9 | 34.0 / **38.5%** ±6.7 |
| old shipped v3@32M | 9.0 / 10.9% ±4.8 | 19.3 / 24.4% ±4.5 |
Beats the old ship beyond the 95% CI on both. Validator: PASS, p95 0.92 ms. Plateau from ~16M on (all checkpoints within CI).
