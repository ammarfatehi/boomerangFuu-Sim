# One practice bot for every empty box of the playstyle grid (IDEAS rows 165, 166; D266)
Allen's words, 2026-12-31. A row is left out only if Allen says so. "Done" only when no row is open.

| # | Allen asked for | Status | Where / what is missing |
|---|---|---|---|
| 1 | "did we train SK117 with this reward? And if not, I think we have to retrain that" | open | it never was; SMCW |
| 2 | "Can we try to fill in the rest of these? And can we try to train them all and see if we can get them all?" | open | the 19 below; WB_maze and MK_push fill two more; four map boxes from afar are not tried, see the table |
| 3 | "add a new column and rename the thrown disk one to direct throw, and then another for bounced throws" | open | the rewards and the counting have it, the picture does not yet |
| 4 | "I think all of them throw directly, but just check for me" | done | D266 |

| Run | Box | Starts from | Paid for | Machine | Result |
|---|---|---|---|---|---|
| SMCW | slash · many · close · wall | SK_117 | box_slash_close_wall 0.9, dash +0.01 | laptop | |
| DMFW | direct · many · far · wall | GA_walk | box_direct_far_wall 0.9, dash +0.01 | laptop | |
| DMCO | direct · many · close · open | RW_4 | box_direct_close_open 0.9, dash +0.01 | pc | |
| DMCW | direct · many · close · wall | GA_walk | box_direct_close_wall 0.9, dash +0.01 | laptop | |
| RFFO | recall · few · far · open | RQ_few | box_recall_far_open 0.9, dash -0.01 | pc | |
| RFFW | recall · few · far · wall | RQ_few | box_recall_far_wall 0.9, dash -0.01 | laptop | |
| RFCW | recall · few · close · wall | RQ_few | box_recall_close_wall 0.9, dash -0.01 | pc | |
| RMFW | recall · many · far · wall | ST_far | box_recall_far_wall 0.9, dash +0.01 | laptop | |
| RMCW | recall · many · close · wall | CR_many | box_recall_close_wall 0.9, dash +0.01 | pc | |
| BFFO | bounce · few · far · open | WB_maze | box_bounce_far_open 0.9, dash -0.02 | laptop | |
| BFFW | bounce · few · far · wall | WB_maze | box_bounce_far_wall 0.9, box_bounce_far_open 0.3, dash -0.02 | pc | |
| BMFW | bounce · many · far · wall | WB_maze | box_bounce_far_wall 0.9, dash +0.01 | laptop | |
| BFCO | bounce · few · close · open | WB_maze | box_bounce_close_open 0.9, box_bounce_far_open 0.3, dash -0.015 | pc | |
| BFCW | bounce · few · close · wall | WB_maze | box_bounce_close_wall 0.9, box_bounce_far_open 0.3, dash -0.015 | laptop | |
| BMCO | bounce · many · close · open | WB_maze | box_bounce_close_open 0.9, box_bounce_far_open 0.2, dash +0.01 | laptop | |
| BMCW | bounce · many · close · wall | WB_maze | box_bounce_close_wall 0.9, box_bounce_far_open 0.2, dash +0.01 | pc | |
| WB_maze | bounce · many · far · open | RQ_few | D263 | laptop | covered: bounced 45% of 66 kills, 38 dashes a minute, 14% close, 25% walls, 72% won |
| MK_push | map · many · close · wall | RW_42 | D262 | | covered: all of its map kills begin within 4.5, 62% behind walls, 42 dashes a minute, 61% won |
| MFCO | map · few · close · open | MK_push | box_map_close_open 0.9, box_map_close_wall -0.5, dash -0.03 | pc | |
| MFCW | map · few · close · wall | MK_push | box_map_close_wall 0.9, dash -0.03 | pc | |
| MMCO | map · many · close · open | MK_push | box_map_close_open 0.9, box_map_close_wall -0.5, dash +0.01 | pc | |
| - | map · few and many · far · open and wall | | | | not trained: only 4 of 259 map kills of 58 bots begin beyond 4.5, no start bot earns anything (told Allen) |

Slash from afar has no boxes: the slash does not reach that far (none in about 1,300 kills counted).
