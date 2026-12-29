# Checklist of Allen's ideas for the RL bot

Every idea from Allen's messages, one row each. A new message with an idea = a new row BEFORE any work. Nothing leaves the list, only its status changes.
`ideas.py` checks it: `python -m allen_bot.ideas` (what is open), `python -m allen_bot.ideas new` (messages not yet gone through). `preflight.py before` refuses a run of more than 3M steps that names no row (`IDEA=17`).

- `in`: part of today's recipe. `running`: a test runs now. `open`: not built, or not tested enough to say. `out`: tested as planned and did not help, or Allen dropped it.
- `in` and `out` need the D-number that shows it. `open` and `running` need the next step.
- **How sure "out" is:** the six recipe runs that differ only by seed score .591 .596 .609 .682 .600 .616 (mean .616, spread .034). Three runs against three can only show a difference of about .05. So "out" mostly means "no clear gain", not "useless". A single run says nothing.

Read up to: 2026-12-29T00:09

| # | Idea | Status | Proof | Next step |
|---|---|---|---|---|
| 1 | Auto router as its own net, fed by the inputs and the prediction net | running | D195 | taught by 34k rated places it wins more real rounds, choosing at every decision: practice +.061 +- .017, exam +.035 +- .016 (inside the main net); as a net of its own +.043 +- .017 in practice. Now: nets that train under it from the start |
| 2 | Auto router with an LSTM | running | D185 | built; 3M try-outs with and without memory |
| 3 | Auto router trained across many different bots, so it works for any of them | running | D187 | taught on one main net it also helps two it never saw (+.024 +- .012 on average). Teaching it on several main nets at once is still to do |
| 4 | Auto router learns mostly from moments near kills and deaths | running | D185 | built: only the 3 s before a kill or death; 3M try-outs |
| 5 | Key places per map, levers, safe area as places | open | D182 | built and tested in the simulator; goes in with row 1 |
| 6 | Navigator over the whole map: jump water, slash crates, hit levers | open | D182 | built and tested in the simulator; goes in with row 1 |
| 7 | Run away as a place (three directions) | open | D177 | with row 1 |
| 8 | No extra reward for nearing the enemy once the router is there | open | D177 | with row 1 |
| 9 | Prediction net of its own, never starts over, feeds main net and router | open | D178 | into the main net: no gain (.604 .603 .617, mean .608 against .616). It still feeds the router: test the router with and without it |
| 10 | More things to predict (slash or throw kills, who holds a boomerang) as homework | out | D161 | level: .619 against .616 |
| 11 | "How much risk am I in", "does a slash kill now" as nets | running | D178 | two of the 23 answers of row 9 |
| 12 | Move rater: score every move, pick the best | open | D183 | first version lost .06 in the exam: it does not see the zone or the map. As a net of its own only if row 64 fails: record moments with all inputs and in sudden death, then the same exam |
| 13 | Learn a base policy off-policy, then imitate it, then fine-tune in a league | open | D165 | after row 12: train a fresh net on the rater's scores |
| 14 | Where would a dash end, asked before dashing | running | D175 | DI_s5, DI_s6; first run .600 is a normal score |
| 15 | Teach pushing the enemy into water and not being pushed | open | D174 | input "who falls if we clash" is in row 14; then the places "water behind him / not behind me" in row 5 |
| 16 | Much bigger net, distil later | running | D176 | BG_s4 waits until the others are done, then s5, s6 |
| 17 | Walks that do nothing taken off the menu | in | D179 | .615 .626 .637, mean .626 (recipe .616): no harm, no proven gain; stays in, the preflight wants a menu without dead choices |
| 18 | LSTM | in | D159 | |
| 19 | Guess the next half second, during training only | in | D159 | |
| 20 | Whole moves instead of buttons | in | D140 | |
| 21 | Fixed inputs (owner of a boomerang, cooldowns, recalling) | in | D148 | |
| 22 | Judge net sees hidden information | in | D32 | |
| 23 | Judge net learns from saved matches | open | D178 | D32 kept a judge between runs, today every run starts a new one: test one taught on the saved matches |
| 24 | Practise against Mick, Juker, aimed thrower, older nets, more time on the hard ones | in | D111 | nobody in it throws and calls back; a bot that does was tried three times on older nets, no gain (D124 to D129) |
| 25 | Save all matches for later learning | in | D178 | was a switch only seq.sh turned on; on by itself since Dec 28 (16 of the 384 matches of every run, 1 GB per 20M). Not in the older code of the big-net runs (bfu-dq) |
| 26 | Practise for 1v1 half of the time, 3-4 players 30%, 6 players 20% | open | D83 | every run since the tournament is 1v1 only, and it shows (D188): with 6 players our nets win .08 of the rounds, an even share is .17. Allen, Dec 28: "1v1 first", so this waits until 1v1 is good enough. Then: finished nets go on with this mix, against the same nets going on in 1v1; scored by `ffaexam.py` and the 1v1 exam |
| 27 | Death costs by number of players | open | D114 | with row 26 |
| 28 | Death costs 1 in a duel | out | D120 | |
| 29 | Bait and juke without being told to | open | D123 | no test shows he does it; measure with `juke_stats.py` once rows 1 to 17 are decided |
| 30 | A run-away skill, a slash skill, a throwing skill, and something that picks | open | D145 | only the sudden-death skill was tried (+.015, out); the auto router covers running away |
| 31 | Endgame bot: survive until sudden death, then push them out | out | D145 | |
| 32 | Pick the best expert at every moment (mixture of experts) | out | D80 | the net and the picker lost to plain Mick; try again only with strong skills (row 30) |
| 33 | Always train a bot, then its exploiter, then against it | out | D131 | hunters did not move the exam score; one more try is worth it once the recipe is final |
| 34 | A big league of random bots with their own styles | out | D156 | |
| 35 | Self-play against his own past | out | D142 | |
| 36 | Overfit a bot to Ian's and Chiraag's | in | D146 | done on purpose, .79 against them; not part of the recipe |
| 37 | Extra starts 2 s before a death, with more randomness; "as wr increases, we start adding samples of replaying at critical losing moments like 4s before losing/dying on the rounds" | running | D199 | closed by mistake with the numbers of another test; on old nets +.033 with extra tries, 0 without (D127); never on today's recipe. Checked without training: from 2 to 3 s before the end the net wins 43 to 62% of its lost rounds, so there is something to learn. Built as LP, waits for a free lane |
| 38 | Start in the middle of rounds, drills | out | D87 | |
| 39 | Reverse curriculum | out | D98 | |
| 40 | Class schedule (first the basics, then the weak spots) | open | D94 | only "slow opponents first" was tried; the order of drills never was |
| 41 | Longer view (gamma .999) | out | D98 | one pair: no difference |
| 42 | Lower learning rate | out | D160 | |
| 43 | Clip more | out | D159 | not run: the step already follows its own limit, and halving that did not help (D160) |
| 44 | Normalise all inputs | out | D152 | level |
| 45 | Normalisation inside the net, weight decay | open | D122 | normalisation was +.030 on the old net; it is part of row 16, test it alone on today's recipe |
| 46 | Attention, transformer | out | D105 | on the old net |
| 47 | Q-learning | open | D116 | never run; the move rater (row 12) is the cheap form of it |
| 48 | Charge half, charge full | out | D170 | |
| 49 | Recall for a while, "keep holding or stop" | out | D168 | .628 against .616; worth another look with more varied opponents |
| 50 | Recall when the enemy is in between, or both are far away | open | D167 | right in about 1 of 8 moments, he picks it in 1%; see whether row 12 brings it. D189: he never picks it, and the rewinder lets go too early to see it: hold it until the disc is back, up to 1.5 s |
| 51 | 6% of possible recalls are blocked by the menu | open | D166 | find the cause |
| 52 | Unarmed: go to the boomerang | open | D166 | is a place of the auto router (row 1) |
| 53 | Shots off a wall, finer aim, where a throw would pass | out | D110 | aim is not what we lack |
| 54 | "If I slash now it kills, unless he reacts within X seconds" | out | D151 | level |
| 55 | "Can slash now", "can throw now" | out | D151 | level, tested together with row 54 |
| 56 | Forced tries of dash, slash, throw, recall | out | D130 | |
| 57 | Output "switch the button" instead of "hold it" | out | D121 | |
| 58 | Merge our best nets into one | out | D123 | helped at first, gone when the teacher left |
| 59 | Search as a teacher | out | D137 | |
| 60 | Train longer | open | D157 | with row 16: 60M if it still climbs |
| 61 | Slashes only for a sure kill or parry (MickBot) | in | D150 | +.094 for Mick, kept as an option; pin a scenario test |
| 62 | Everything that works in one net, trained long | open | | after the running rows: the winners together, three runs, then the real run |
| 63 | GRPO instead of PPO: rewind the simulator, try several moves from the same moment, the comparison is the advantage | out | D186 | two trials; three seeds in pairs at equal steps: .638 with, .645 without, three times slower. The rewinder stays as a tool that finds mistakes and teaches the auto router |
| 64 | "Shouldn't the main net just be the move rater?": one net whose output per move says how good the move is, softmax picks | out | D186 | pulling the odds by the rating of each move was the second trial of row 63: no gain |
| 65 | "teacher student model where the teacher sees like even more game data like the opponent's inputs": a teacher that sees hidden state and the enemy's buttons, a student that copies it with normal inputs | open | D187 | for places, knowing the opponent's hidden state adds .012 +- .012: little to gain. Not tested for moves |
| 66 | "reduce the number of moves we have, so that we also have a limited number of moves and separate direction and aim" | out | D192 | pick the kind of move first (about 7), then its direction or aim; measured: 1 of 8 dash directions, 2 of 18 aims, 1 of 8 slash directions carry nearly all; fresh nets, three seeds against LK (.626). three seeds against a fresh control Three seeds: .643 against .699 without it, behind in all three |
| 67 | "the keep holding or stop choice could be helpful. And I would bet we probably did something wrong there" | open | D192 | row 49 again: likely mistake (D190): it helped only the recall, while the throws had died out; again in the specialist of row 68, then with row 66. again as TH: two steps + hold, and with the D170 dash fix, which no recipe run had Three seeds: better than two steps alone (.681 against .643, 3 of 3) but behind the plain recipe (.699). Left: hold on the plain menu |
| 68 | "a lead agent that is really good at all the throwing and recalling stuff ... has Ian's playstyle or something", so that ours learns both to do it and to play against it | open | D194 | trained thrower (TC_s6), CB, RB (D157) and a script (rusher, five versions) all fail the bar for a stand-in: none crashes with us while its disc is in the air. Paused; the auto router attacks the same loss from our side |
| 69 | "what's the real reason we do not throw and recall much at all" | running | D191 | throwing dies out in training and recall is a coin toss of the run (6 of 12 nets); each half alone wins nothing. To prove: a net that learns the whole loop. a net that recalls nearly always still does not throw, so the missing recall is not the reason |
| 70 | "Ian's bot ... learned to dash into the enemy while recalling as a way of killing ... Is there a way we can learn this behavior too? ... he rewarded his bot for like slamming into people ... long horizon ... rewards do seem kind of sparse" | open | D196 | over half of its kills on us are slam, then recall; 1 to 4% of ours. Forced on our net the whole combo loses (.338 against .467), so no bonus and no script. Left: a net that learns the timing itself, needs practice with the disc out |
| 71 | "the sandwich attack ... the right answer would probably be like getting out of that area ... if the auto router can detect this situation and just start routing the bot away" | running | D196 | the places away, away left, away right exist; the router picks them 31% in a sandwich, 25% otherwise. Forced walking off or away, no dash, stand and slash: none better so far (300 rounds each) |
| 72 | "have the auto router support like a urgency ... a dynamic value that the auto router suggests, like, hey, you should really follow this and you get more reward if you do" | open | D196 | the taught router rates every place, so how far the best is ahead of the rest is that number: pay times that. After the router is taught on the healthy net |
| 73 | "is there a guaranteed like distance where if we slash them, they are completely unable to attack us or escape" | running | D196 | yes: within 3 (he acts .05 s late or more). Comes up .25 times a round against Self-play A, he takes 80% of them. As an input it was level (row 54), but practice opponents are hardly ever without their disc |
| 74 | "if somebody is unarmed, we should theoretically be able to just like throw a boomerang at them ... figure out that distance as well" | running | D196 | 4 with a tap, 6 with a full charge if he reacts .1 s late; 6 and 10 at .2 s. Rules that throw there are being played against our own choice |
| 75 | "maybe we can have them as inputs, as features towards the bot"; "a feature that says that it's extremely safe to throw against the unarmed targeted enemy"; "y isn't it 100% whenever they're unarmed and close?" | running | D197 | found: for a third of a second after a dash he cannot turn, and the throw goes where he faces. With a working aim a tap within 3.2 kills 94% (Self-play A, n=48; the 71% first given was a miscount) and 90% (practice thrower, n=20); with a dead one 8% and 27%. The misses: he dashes away, so the input needs his dash clock. First row 76, then this input. Not in the AL runs; the slash twin (row 54) was level before the aim fix and is tried again with it |
| 76 | "sometimes it's advantageous to just throw in the direction we're facing, but maybe we should also have a flag that makes it so that the model knows whether the joystick changes throwing direection at all? but i dont want that to cause the model to never throw in the direction we're facing" | running | D197 | `--aim-lock`: one throw stays on offer then, the one that goes where he faces; and the flag with where it goes. Count throws while he cannot turn First 20M: .674 against .724, ahead only up to 6M: the other learned to live with the dead aim; seeds 4 (PC) and 5 (Mac) are running |
| 77 | "is it better to instead represent the throwing direction as just one number? and it's like how far away from the angle to the opponent should we throw? like 0 is directly at the opponent, + is to the right, - is to the left"; "and like slashing direction could be the same?" | open | D197 | the angle is already counted from the opponent, 0 = straight at him, both sides; new is one sliding number in place of 18 steps (8 for a slash). Proposal: ordered steps, so that neighbours learn together (arXiv 1901.10500), after rows 66 and 76 are judged |
| 78 | "if we're winning so much against practice bots, should we be upgrading our practice bots with harder ones?" | open | D131 | harder was tried: strong nets of ours -.025 (D131), own past selves +.004 (D142), league of 80 -.022 (D156). Missing is a bot that throws, slams and recalls (row 68); those we trained could not aim after a dash either (D197). Why the league failed: D198. If `--aim-lock` passes: train the thrower of row 68 again with it |
| 79 | "what about a safe to slash? im imagining if they dash to escape our slash, we could throw right after?" | open | D200 | the "safe to slash" half is rows 54 and 73; goes in with the input of row 75. The slash and then the throw: checked, no: the throw is shut for .70 s after a slash and his dash is back after .55 s (3 of 50 die at 4 to 5 away, and we die in 30%). Inside 4 the slash alone kills 20 of 23. Up to 2.75 a slash is a guarantee even against a frame-perfect dash; a throw never is |
| 80 | "for ian's bot, if he's recalling, we should be able to just walk up to him and slash and kill him cuz he gotta run and cna't recall right? only way we can go wrong here is by dashing up to him too close and he disarms us so we cant be dashing into him too close. can u check for this behavior after we train for this" | open | D201 | `recallpunish.py`: to run on every new 20M net against Self-play A. Before: he dies 11%, we die 16% of such moments. The idea holds (31%, 14%) if we also slash his returning disc away and do not slash while he dashes. No practice bot recalls like that (needs row 78) AL_s6: 17% and 21%; K2_s6 13% and 18% |
| 81 | "let's analyze the moments where they dash at us. what's the counterplay there? can we like walk backwards and space them out to slash them?"; "what about walking in some other direction like sideways?" | open | D202 | yes from 5.5 away (back, or back and aside: he misses, the slash as his dash ends kills 88%), aside from 6 (97%); from 5 or nearer no walk escapes. He starts it from under 5 in 8 or 9 of 10. Against him: walk in, wait out the dash, then slash, and slash his disc away: he dies 35%, we 10%, now 13% and 14%. Our nets are locked by their own dash or slash in 86% of these dashes. Waits for a practice bot that does it (row 78) |
| 82 | "should we create some situations in training that we tend to fail on by dashing in, where the only fix is to do it properly and not end up stun locked?" | open | D203 | yes, with an enemy that punishes it. Doing it properly wins 66% against 49% of such rounds against Self-play A; but against the practice thrower dashing in wins 98%, and with Mick and Juker the moment never comes. First the enemy (row 78; bar: properly wins .10 more against him), then the situations |
| 83 | "adding a new point in the autorouter, like 'juke/dodge range'? ... a singular point where if the enemy dashed in the direction it's facing rn, or is dashing, it will end up in that X spot. and that spot has a kill circumference where if we are within that radius, we can immediately slash them. but we also can't be in the path of the dash ... also need to account for like walls ... the nearest point on that kill circumference to us that isn't in the path of their dash" | open | D204 | built (`dodge.py`) and right in the simulator (353 of 359 kills), but no gain in real rounds: once he has dashed walking straight in does as well (71% against 69%), waiting on it before loses (56%). Not in the router; leaving it out is for Allen to say |
| 84 | "maybe it would also be helpful to know the distance from the target point as an output from the navigator. that would help to know if we can dash towards that point or if it would overshoot" | in | D204 | 13 new inputs: does a dash to each place fall short, fit or overshoot; right within .04 of a dash. No run has used it yet |
| 85 | "start a new session that will work on profiling our sim / training and see what else we can do to make this take less time" | open | | own session "Make sim and RL training faster", branch train-speed |
