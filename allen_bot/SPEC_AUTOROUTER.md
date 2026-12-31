# Auto router and navigator: what Allen asked for

One row per thing asked, in Allen's own words. `spec.py` reads this table; `preflight.py before` runs it for every `--goals` run and
refuses one of more than 3M steps while a row is open. A new message about this design = a new or changed row BEFORE any code.
Status: `done` needs a test that proves it. `open` = not built. `later` needs Allen's own words agreeing to wait, in the proof column.
Never call it built, or "your way", while a row is open: list the open rows instead.

| # | Allen's words | Status | Proof |
|---|---|---|---|
| 1 | "the auto router will also take in the prediction net" | done | test_router.py::test_same_inputs_and_the_prediction_net_goes_into_both |
| 2 | "Should we separate the auto router out" / "separate some nets" | done | test_router.py::test_it_learns_which_place_wins_and_nothing_else_moves |
| 3 | "choose, like, which of the 8 locations or something like that ... or, like, any key locations that matters on the map ... maybe it's different for each map" | done | test_goals.py::test_spots_differ_per_map_and_he_gets_there |
| 4 | places: "a switch" | done | test_goals.py::test_a_lever_is_a_place_and_gets_hit |
| 5 | places: "nearest in bounds area" | done | test_goals.py::test_in_bounds_when_the_arena_shrinks |
| 6 | "maybe we should also add an option for like just going away from the enemy in a certain direction" | done | test_goals.py::test_away_is_behind_him_left_or_right |
| 7 | "run the auto router every single frame" | done | test_goals.py::test_he_can_change_his_mind_at_any_moment |
| 8 | "We should just feed the same inputs as the mainnet into the auto router" (no hand-written danger rule) | done | test_router.py::test_same_inputs_and_the_prediction_net_goes_into_both |
| 9 | "the navigator will like look at the entire map data and like use like A* or flood fill" | done | test_routes.py::test_levers_open_ways_that_walking_cannot |
| 10 | "Sometimes you gotta jump across water" | done | test_routes.py::test_he_jumps_slashes_and_hits_levers |
| 11 | "sometimes you gotta like slash crates" | done | test_routes.py::test_he_jumps_slashes_and_hits_levers |
| 12 | "sometimes you gotta like hit a lever to go through a gate" | done | test_routes.py::test_levers_open_ways_that_walking_cannot |
| 13 | "that navigator output will basically be going to the mainnet ... you want to go in this joystick direction" | done | test_goals.py::test_widths |
| 14 | "you'll get this reward for going into that direction" | done | test_goals.py::test_he_gets_there_and_is_paid_for_it |
| 15 | "remove the reward for going towards the enemy" | done | test_spec.py::test_no_pay_for_the_enemy_beside_the_router |
| 16 | "more training data that is close to kills and winning and losing" for the auto router | done | test_router.py::test_only_the_time_before_a_kill_or_death |
| 17 | "Doesn't the prediction net also go into the main net" | done | test_router.py::test_same_inputs_and_the_prediction_net_goes_into_both |
| 18 | "Should we separate the auto router out and add an LSTM?" | done | test_router.py::test_the_workers_carry_both_memories_and_training_sees_what_was_played |
| 19 | "should we be training the auto router separately across like a bunch of different bots and models" (tried with six bots against 64 enemies, D285: no better than the one from one bot, so that one stays) | done | test_placerec.py::test_a_recording |
| 20 | "adding a new point in the autorouter, like 'juke/dodge range' ... the nearest point on that kill circumference to us that isn't in the path of their dash" (he dashes the way he faces, or is dashing: where he ends, walls counted) | later | Allen, 2026-12-31: "Now we can leave it out" (built, right in the simulator, no gain in real rounds: D204) |
| 21 | "to know the distance from the target point as an output from the navigator. that would help to know if we can dash towards that point or if it would overshoot" | done | test_goals.py::test_a_dash_to_a_place_falls_short_fits_or_overshoots |
