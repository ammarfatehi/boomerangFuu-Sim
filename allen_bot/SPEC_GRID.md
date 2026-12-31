# One practice bot for every empty box of the playstyle grid (IDEAS rows 165, 166; D266)
Allen's words, 2026-12-31. A row is left out only if Allen says so. "Done" only when no row is open.

| # | Allen asked for | Status | Where / what is missing |
|---|---|---|---|
| 1 | "did we train SK117 with this reward? And if not, I think we have to retrain that" | open | SMCW, from SK_117: 10% against PC_s55, box missed (D268, cause not known); the box is tried again from WS_pat (SMCW2) |
| 2 | "Can we try to fill in the rest of these? And can we try to train them all and see if we can get them all?" | open | first try: none of eight in its box (D268); seven again (grid2, grid2_map), waiting for the standard inputs. Not tried any more: map from afar (4), and with Allen's ok (2026-12-31) recalled from behind a wall (4) and bounced up close (4), which hardly happen. Bounced, few and many, afar, walls: still empty, no new run yet |
| 3 | "add a new column and rename the thrown disk one to direct throw, and then another for bounced throws" | done | rewards, counting and picture |
| 4 | "I think all of them throw directly, but just check for me" | done | D266 |

| Run | Box | Starts from | Paid for | Machine | Result |
|---|---|---|---|---|---|
| SMCW | slash · many · close · wall | SK_117 | box_slash_close_wall 0.9, dash +0.01 | laptop | missed: 10% won, direct throws |
| DMFW | direct · many · far · wall | GA_walk | box_direct_far_wall 0.9, dash +0.01 | laptop | missed: 28% won, dashes farmed |
| DMCO | direct · many · close · open | RW_4 | box_direct_close_open 0.9, dash +0.01 | pc | missed: 32% won, dashes farmed |
| DMCW | direct · many · close · wall | GA_walk | box_direct_close_wall 0.9, dash +0.01 | laptop | missed: 39% won, dashes farmed |
| RFFO | recall · few · far · open | RQ_few | box_recall_far_open 0.9, dash -0.01 | pc | missed: 76% won, 37 dashes |
| RFFW | recall · few · far · wall | RQ_few | box_recall_far_wall 0.9, dash -0.01 | laptop | stopped before it began |
| RFCW | recall · few · close · wall | RQ_few | box_recall_close_wall 0.9, dash -0.01 | pc | missed: 79% won, 32 dashes, no wall |
| RMFW | recall · many · far · wall | ST_far | box_recall_far_wall 0.9, dash +0.01 | laptop | stopped before it began |
| RMCW | recall · many · close · wall | CR_many | box_recall_close_wall 0.9, dash +0.01 | pc | missed: 80% won, 4% walls |
| BFFO | bounce · few · far · open | WB_maze | box_bounce_far_open 0.9, dash -0.02 | laptop | stopped before it began |
| BFFW | bounce · few · far · wall | WB_maze | box_bounce_far_wall 0.9, box_bounce_far_open 0.3, dash -0.02 | pc | missed: 82% won, 33 dashes, 15% walls |
| BMFW | bounce · many · far · wall | WB_maze | box_bounce_far_wall 0.9, dash +0.01 | laptop | stopped before it began |
| BFCO | bounce · few · close · open | WB_maze | box_bounce_close_open 0.9, box_bounce_far_open 0.3, dash -0.015 | pc | missed: 77% won, 32 dashes, 6% close |
| BFCW | bounce · few · close · wall | WB_maze | box_bounce_close_wall 0.9, box_bounce_far_open 0.3, dash -0.015 | laptop | stopped before it began |
| BMCO | bounce · many · close · open | WB_maze | box_bounce_close_open 0.9, box_bounce_far_open 0.2, dash +0.01 | laptop | stopped before it began |
| BMCW | bounce · many · close · wall | WB_maze | box_bounce_close_wall 0.9, box_bounce_far_open 0.2, dash +0.01 | pc | stopped |
| WB_maze | bounce · many · far · open | RQ_few | D263 | laptop | covered: bounced 45% of 66 kills, 38 dashes a minute, 14% close, 25% walls, 72% won |
| MK_push | map · many · close · wall | RW_42 | D262 | | covered: all of its map kills begin within 4.5, 62% behind walls, 42 dashes a minute, 61% won |
| MFCO | map · few · close · open | MK_push | box_map_close_open 0.9, box_map_close_wall -0.5, dash -0.03 | pc | fills the box beside it, map, few, close, walls: 52% won, 65 map kills, all close, 69% walls, 18 dashes |
| MFCW | map · few · close · wall | MK_push | box_map_close_wall 0.9, dash -0.03 | pc | fills the box beside it, map, few, close, open: 60% won, 69 map kills, all close, 26% walls; only just few, 24.9 dashes |
| MMCO | map · many · close · open | MK_push | box_map_close_open 0.9, box_map_close_wall -0.5, dash +0.01 | pc | missed: 59% won, 44 map kills, 48% walls (that box is MK_push's) |
| - | map · few and many · far · open and wall | | | | not trained: only 4 of 259 map kills of 58 bots begin beyond 4.5, no start bot earns anything (told Allen) |

Slash from afar has no boxes: the slash does not reach that far (none in about 1,300 kills counted).
