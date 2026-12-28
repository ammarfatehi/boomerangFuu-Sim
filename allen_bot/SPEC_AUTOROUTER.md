# Auto router and navigator: what Allen asked for

One row per thing asked, in Allen's own words. `spec.py` reads this table; `preflight.py before` runs it for every `--goals` run and
refuses one of more than 3M steps while a row is open. A new message about this design = a new or changed row BEFORE any code.
Status: `done` needs a test that proves it. `open` = not built. `later` needs Allen's own words agreeing to wait, in the proof column.
Never call it built, or "your way", while a row is open: list the open rows instead.

| # | Allen's words | Status | Proof |
|---|---|---|---|
| 1 | "the auto router will also take in the prediction net" | open | |
| 2 | "Should we separate the auto router out" / "separate some nets" | open | |
| 3 | "choose, like, which of the 8 locations or something like that ... or, like, any key locations that matters on the map ... maybe it's different for each map" | open | the 8 are there, spots per map are not |
| 4 | places: "a switch" | open | |
| 5 | places: "nearest in bounds area" | open | |
| 6 | "maybe we should also add an option for like just going away from the enemy in a certain direction" | done | test_goals.py::test_away_is_behind_him_left_or_right |
| 7 | "run the auto router every single frame" | done | test_goals.py::test_he_can_change_his_mind_at_any_moment |
| 8 | "We should just feed the same inputs as the mainnet into the auto router" (no hand-written danger rule) | open | true while it is part of the main net; prove it again for its own net |
| 9 | "the navigator will like look at the entire map data and like use like A* or flood fill" | open | walls yes, but gates only where they start |
| 10 | "Sometimes you gotta jump across water" | open | |
| 11 | "sometimes you gotta like slash crates" | open | it walks round them |
| 12 | "sometimes you gotta like hit a lever to go through a gate" | open | |
| 13 | "that navigator output will basically be going to the mainnet ... you want to go in this joystick direction" | done | test_goals.py::test_widths |
| 14 | "you'll get this reward for going into that direction" | done | test_goals.py::test_he_gets_there_and_is_paid_for_it |
| 15 | "remove the reward for going towards the enemy" | done | test_spec.py::test_no_pay_for_the_enemy_beside_the_router |
| 16 | "more training data that is close to kills and winning and losing" for the auto router | open | |
