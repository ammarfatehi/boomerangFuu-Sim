# What to use for what

One command, `bfu` (`C:\Users\Allen\bin\bfu` runs `allen_bot/bfu.py` of the worktree you are in), does the jobs that come back every day, on the PC and the laptop alike. It works in any folder of this PC (Git Bash or PowerShell).
**Do not write your own script for one of these jobs.** Between Dec 18 and 30 at least 15 launches written by hand went wrong: settings forgotten, the laptop asleep, the wrong bot trained, a queue that never
started, another session's folder overwritten. `bfu` checks for each of them. If it cannot do what you need, teach it (`bfu.py`, `bfu_there.py`, `bfu_play.py`; tests in `test_bfu.py`).

| You want | Type |
|---|---|
| see what runs, waits, died, and the time left | `bfu status` |
| train something, or compare two settings | write a plan (below), `bfu start plans/NAME.toml` |
| hear when it is done or broken | `bfu wait NAME` in the background |
| end it early | `bfu stop NAME` |
| let a plan that waits go on at the other machine | `bfu move NAME`, when `bfu status` says ROOM: it works out which plan to move and the time saved. `--check` only looks. Code, nets, runs and saved states go along; start `bfu wait NAME` again afterwards |
| end obviously bad runs early | nothing: `bfu start` watches every run and cuts them, `bfu status` says why. `cut = false` in the plan turns it off; `python -m allen_bot.curvewatch RUN_DIR` asks about one run |
| know whether it is better | `bfu judge NAME` |
| tell Allen what came out | `bfu result NAME good\|bad\|unclear "one or two plain sentences"`: on the page he looks at. Every finished job needs it; NAME/ARM for a meta bot (`metas = true` in the plan) |
| show Allen a training that you start later | `bfu later plans/NAME.toml --after "the 300M training"`: on the page under "Starts later", until `bfu start`. `--drop` takes it away |
| see that page | `bfu board` (`--open` shows it on the laptop). `title` and `about` in the plan are what he reads there: plain words, one short sentence of what we are testing |
| let Allen play a bot of the league | the tab "Meta bots" of that page: the bots of `league.toml` by style and generation, a click opens the game on the laptop with the bot picked. After a change of the league run `bfu league`: it tries the new ones in 8 rounds and puts them into the game |
| compare nets that have scores already | `bfu judge --score pc:~/src/.../a.json --arm old=A_1 --arm new=B_1,B_2` |
| let Allen play against a net | `bfu play ALW_1`, afterwards `bfu play --done` |
| put rounds of net A against net B into Allen's replay list | on the laptop: `python -m allen_bot.addreplays "Edge bot"=A.pt "Main bot"=B.pt --win 1 --count 3` |
| put bots into the list Allen picks from | `bfu add "Edge bot=laptop:~/src/bfu-edg/n/MK_push.pt" ian chiraag ammar` |
| bring the game on the laptop up to date | `bfu game`; `bfu status` says which commit it has and when it is behind |
| know who is in the league, or put a bot in | `bfu league`; `bfu league add NAME=laptop:~/.../net.pt --box "slash many close open"`. The list is `league.toml`; in a plan `[pool] league = 1` stands for everybody |
| know whether a bot still plays its style after training | `bfu style NAME`: every saved net against its parent, and the strongest that keeps it |
| train practice bots long, and stop those that lose their style | `style_every = 10_000_000` and a `style` for every arm in the plan (`plans/gen3pc.toml`); `bfu league stages PLAN` puts every version that kept its style into the league |
| put several saves of one bot into the league | `bfu league add L300_200=pc:~/.../ckpt_200M.pt --flagship --of L300 --at 200`; all with the same `--of` share one bot's time (`bfu league stages` does it by itself) |
| get a new speedup into the trainings that already wait in line | `bfu speedup` (`bfu start` does it by itself) |
| test what you changed | `bfu test` (all tests that use it), or `bfu test edges env.py`; `--all` for every test file. Never pytest on this PC |
| run a measuring script of yours | `bfu run SCRIPT.py ARGS`: on the laptop, with your folder as it is |
| know why robot programs on the PC have only 4 threads | while bots train there, calculations of the robot sessions stay on 4 of the 16 (Allen's yes): 300M steps would take 20 h otherwise. Nothing to do, the board's process does it; `bfu limit` says how many, `bfu limit off` and `on` switch it |
| write a section into DESIGN_LOG.md | `bfu log "TITLE"` gives you the heading with a number nobody else gets |
| all options of one of them | `bfu help start` |

## A plan
```toml
name  = "lam"                     # its folder becomes ~/src/bfu-lam
where = "laptop"                  # or "pc"
why   = "D257, row 156: lambda .85 against .90, from scratch"
idea  = 156
steps = 20_000_000
stop_at = 6_000_000               # optional
test  = ["--gae-lambda"]          # the only setting that may differ between the arms

[pool]
practice = 1                      # the seven usual practice bots
"past:pc:~/src/bfu-res/nets/x/ALW_1.pt" = 2

[arms.L90]                        # the first arm is what the others are compared with
seeds = [7, 8]                    # 2 first, more only if it is close
args = "--gae-lambda 0.90"
[arms.L85]
seeds = [7, 8]
args = "--gae-lambda 0.85"
```
**2 seeds an arm first, more only if it is close** (Allen, 2026-12-31). `bfu start` refuses a new test with more. If the judge says CAN'T TELL and the answer changes what we do, add seeds to the same plan (5 an arm at most) with `more = "what the judge said, and why it matters"`, commit, start it again: finished runs stay, the new ones train on the same code, all are scored together.
**A flagship from scratch: start 3, keep the best at 3M** (Allen, 2026-12-31), 4x the size: `--arch 768 64 128 2 --lstm 384` (`--lstm 384` alone is only 2x and is refused): `seeds = [1, 2, 3]` and `keep_best_at = 3_000_000`. The best is the one with the most wins and bounce or recall kills together (D284); it goes on where it stopped. `bfu start` refuses a single one. One flagship a generation, `where = "pc"` (4x costs 58 minutes there against 55 for 2x, alone), the rest of the compute is for meta bots (Allen, D291). Never for comparing recipes: dropping weak nets hides what a recipe does.
**Who a flagship trains against** (Allen, 2027-01-01, D322): `league = 1`, nothing else. The shares stand in one place, `league.toml`, `[shares.flagship]` (today 20% practice bots, 55% strong ones, 15% the rest, 10% those it gets worse against) and `[shares.meta]` for plans with `metas = true` (10, 65, 15, 10, and strong means flagships only), and every plan with `league = 1` gets them; a plan that types them is refused unless it compares shares. Do not raise the practice share because Ian, Ammar or Chiraag come out better with it: that is fitting to the test.
Start from a trained net where the question allows it: equal trainings then end about 4 points apart, from scratch 5 to 10 (D284).
**Every net gets the same inputs, always** (`standard.py`: where the map ends, true dash clocks, who moves first, where a clash throws, where each dash lands, an enemy arrow that never leads into a corner, the navigator, which map it is), and a start net that lacks one is taught it first. A new input that proves itself goes into that list, nowhere else. A control without them says why: `OLD_INPUTS = "..."`.
Everything not said is the main bot's recipe, the same on both machines. Keep plans in `allen_bot/plans/` and commit them: they are the record of the run. `bfu start` then
1. refuses a plan with a typo, with two equal arms, or with a difference that is not the test;
2. makes the folder with exactly your last commit, copies the nets that are on the other machine, asks `xs.sh` for the final arguments and shows what differs;
3. trains every arm for a moment and compares what it trained with what was asked;
4. starts all runs in the line of the machine, says **STARTED** only once steps go up, and at the end averages the last three nets and plays the exam.

The same plan again goes on where it broke off.

## The judge
Two trainings with the same settings end about 2.3 points apart by luck (66 runs of 30 kinds). That is in the margin, so one run against one run shows nothing under 6.5 points; three against three, 3.6; six against six, 2.4.
"CAN'T TELL" means just that: not "no difference", and not "a little better".

## Tests run on the laptop
`bfu test` takes your folder as it is (uncommitted changes and new files too) to a folder of its own on the laptop and plays the test files side by side, long ones in parts that take equally long (it remembers how long each test took). About 5 s until they run. What fails is played again
without your change: `YOUR CHANGE` or `failed before it too`. What several tests of a file need and takes long (reference rounds) belongs in `testshare.once`: one part works it out, the others read it. Two calls at once get a folder each. If the laptop sleeps, the PC does it on 4 of its 16 threads. Tests on the PC wait for their place among the checks and for 2.5 GB.
Why: on 30 December tests, measuring scripts and other programs cost the PC's trainings a third of their time, and the tests themselves took several times as long as on the laptop, whose trainings always go first (`cores.py`).
So `pytest allen_bot/...` on the Windows side refuses (`ALLEN_TEST_HERE=1`: here all the same).

## Speedups reach every training
A change that makes something faster and leaves the results as they are is ONE commit, with `LEVEL = N` in `speedups.py`, `## Speed N` in DESIGN_LOG.md and the last line `Speedup: N`. Merge it, push it, run `bfu speedup`.
Trainings that wait in line then get this commit and nothing else of the newer code, so a comparison keeps its recipe; what trains goes on as it is. After that no training starts on older code on that machine.

## What bfu uses, and what stays by hand
| File | What it is |
|---|---|
| `xs.sh` | one training with its checks. Refuses to be called by hand (`ALLEN_BY_HAND=1` for a real exception) |
| `trainq.py` | the line of a machine: which training runs next, by memory and places. Checks: finished trainings first, scoring jobs last; one that takes over 4 minutes lets a training's check go beside it. Your own long job: `trainq.py take check NAME --pid $$` |
| `bfu_jobs.py` | the one list of all jobs, speeds and ends of both machines: `look()`. Show or read a job only from there or from `~/.bfu_runs/board/state.json`, never count it anew |
| `battery.sh` | the laptop trains above 50% battery, pauses there, goes on with its charger |
| `pcsync.sh NAME sim`, `macsync.sh NAME` | a folder with the last commit, for tests by hand. Never into another session's folder |
| `standard.py` | the inputs every net gets |
| `league.toml`, `boxes.py` | the league, and the count of how a bot fights. recall = it calls its boomerang back, return = it comes back by itself (D307) |
| `preflight.py`, `gate.py` | the checks around a training: does it play in the real match as in training |
| `quickexam.py`, `avgnet.py` | the exam against the submitted bots, and the mean of a run's last nets |
| `loop.sh`, `rwq.sh` | the league loop of D213 with randomly paid bots |
| `ideas.py`, `IDEAS.md` | every idea of Allen's is a row before any work |
| `bottest.py` | how long the match bot thinks, and whether two versions decide the same in the same recorded rounds |
| `fastbot.py` | the match bot on the compiled code, by itself wherever that is there; `ALLEN_BOT_NUMPY=1`: without. `bfu play` and `bfu add` take the compiled code along |
| `speedtest.py`, `speedups.py` | how fast a training is, and that a folder has the newest speedups |

The queue scripts of December (`tsq.sh`, `wsq.sh`, `lstmtrain.sh`, `league.sh` and 29 others) are gone, because they kept being copied with their old settings. To look one up: `git show 99170c8:allen_bot/tsq.sh`.
