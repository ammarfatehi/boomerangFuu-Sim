# Real-game 60 fps clips (LevelRooms, 1600x900, real Local Play match)

These were recorded through BfuBridge with `start_match {"showcase": false}`. That gives a real match with the gameplay camera, CONTROLS/READY/GO screens and the round-end trophy screen. The old clips came from the title-screen attract demo and have been replaced. The `continue_round` bridge command presses Continue on CONTROLS and on the round-end screen; `recorder/scenarios/director.py` does this automatically. The mp4s are gitignored, so they exist only on this Mac. Times below are seconds into each clip.

| clip | action at | notes |
|---|---|---|
| real_dash.mp4 | 0.5 s | dash to +x |
| real_slash_armed.mp4 | 0.5 s | armed slash to -x (teal popsicle) |
| real_aim_charge_1s_throw.mp4 | aim 0.47 s, release 1.48 s | 1 s hold facing south |
| real_throw_charge_series.mp4 | see director_log_showcase.json minus 17.3 s | 16 throws: holds of 1, 18, 36 and 60 ticks × directions E, N, W, S. Recording: recordings/scripted_showcase_round_20261213_022116_949_r1_LevelRooms.jsonl |
| real_stun_parry_clash.mp4 | stun begins 0.56 s (0.4 s) | simultaneous slashes cause a clash with pushback |
| real_disc_kill_sliced.mp4 | 0.69 s | carrot killed by a thrown disc; the disc drops at 1.04 s |
| real_victory_pose.mp4 / _2 | circle wipe onto the winner at about 1 s, then the trophy screen | round end |
| real_spawn_round_start.mp4 / _2 | READY/GO at 0–1 s | |
| real_fall_into_water.mp4 | Falling at 0.6 s, Dead at 1.28 s | west pool |
| real_book_idle_pickup.mp4 | pickup at 0.8 s (fire) | powerups_a round 7; idle book visible before that |
| real_book_idle_pickup_2.mp4 | book from 0.0 s, pickup at 2.16 s (teleport) | powerups_a round 8 |
| real_shield_on_spawn_and_break.mp4 | breaks at 3.4 s, 4.3 s | shields active from round start |
| real_explosion_and_shield_pickup.mp4 | explosion at about 0.6 s (no kill), shield pickup at about 0.7 s | powerups_b round 8 |
| real_disc_landing.mp4 | Dropped at about 0.73 s | |

Missing: a burnt (explosion) **kill**. No bot landed one in two powerup matches.
real_fall_rec1.mp4 was already truncated when I copied it at 16:35, because it was copied while still being written. It has been removed; use real_fall_into_water.mp4 instead.
Full videos: real_showcase.mp4, real_powerups_a.mp4, real_powerups_b.mp4. Logs: director_log_*.json. Recordings: recordings/scripted_showcase_*, scripted_powerups/, scripted_powerups_b/.

## real_disc_landing_close.mp4 (2026-12-13, local only)
- Close-up crop (560x315 px from the 1600x900 game capture; the disc is about 50-60 px across) of a real LevelEnclosed match driven by the director `landing` scenario. Player 1 throws (0.2 s charge) into open floor; player 0 lunge-kills player 1 4 ticks later; the ownerless disc goes Free, slides and lands.
- Clip t = 0 is game capture t = 18.0 s. The throw release is at clip ~0.0 s (round 1 tick 389), the kill lunge at ~0.1 s (tick 397), and **Dropped at clip 1.81 s (tick 440)**; the disc turns grey there and stays put to the end (4.5 s).
- The camera eases in for the kill slow-mo, so the frame drifts slightly during the first ~1 s.

## real2 close-ups (2026-12-13, PC; mp4s are gitignored)
Cut from C:\Users\Public\claude_real2\real2_enclosed_raw.mp4 / real2_rooms_raw.mp4 (1600x900, 60 fps; `director.py real2`, 2 players, no powerups). Crops are 560x315 unless noted; the gameplay camera follows the players, so the frame drifts a little. Times are seconds into each clip, from director_log.json (video_s minus the clip start).

| clip | raw window | events |
|---|---|---|
| real2_dash_0.mp4 | enclosed 16.4-17.9 s | dash +x at 0.29 s (carrot, slot 0) |
| real2_dash_1.mp4 | 18.1-19.6 s | dash +y (up screen) at 0.32 s |
| real2_dash_2.mp4 | 20.0-21.2 s | dash -x at 0.31 s |
| real2_dash_3.mp4 | 21.1-22.6 s | dash -y at 0.27 s |
| real2_slash_kill_0.mp4 | 22.9-25.4 s | armed slash +x at 0.28 s; it lunges into the donut and slices it (about 1.4 s) |
| real2_clash_0.mp4 | 38.1-40.0 s | both slash from 3.3 wu at 0.27 s; both alive at 1.82 s |
| real2_clash_1.mp4 | 40.5-42.4 s | both slash from 3.06 wu at 0.29 s |
| real2_clash_2.mp4 | 43.0-44.9 s | both slash from 3.01 wu at 0.22 s |
| real2_disc_kill_front_0.mp4 | 45.5-47.6 s | aim 0.24 s (0.3 s charge), release 0.54 s, victim dead 0.59 s (hit from the front) |
| real2_disc_kill_right_1.mp4 | 59.0-61.1 s | aim 0.18 s, release 0.48 s, dead 0.58 s (hit from the right) |
| real2_disc_kill_behind_2.mp4 | 72.5-74.6 s (640x360) | aim 0.17 s, release 0.46 s, dead 0.56 s (hit from behind) |
| real2_water_fall_0.mp4 | rooms 29.3-31.3 s (800x450) | avocado walks into the west pool: in the water at about 1.0 s, splash ring by 1.6 s (round 2 ticks 226 Falling -> 267 Dead) |

The second armed slash (slash_1) landed after the round had ended.

### real2b fill-ins (2026-12-14, PC)
Cut from C:\Users\Public\claude_real2b\real2b_enclosed_raw.mp4 / real2b_rooms_raw.mp4 (`BFU_REGION=0,0,2560,1440 director.py real2b`: the game ran fullscreen, so capture is scaled to 1600x900). Same setup as real2. Victim (carrot, slot 1) faces +y (up screen); the avocado (slot 0) throws with a 0.3 s charge from 5 wu.

| clip | raw window | events |
|---|---|---|
| real2_disc_kill_left_3.mp4 | enclosed 13.1-15.2 s (640x360) | aim 0.26 s, release 0.55 s, dead 0.60 s (hit from the left; round 1 t497/515/518) |
| real2_disc_kill_behind_right_4.mp4 | enclosed 26.7-28.8 s (640x360) | aim 0.23 s, release 0.53 s, dead 0.62 s (hit from behind-right; round 2 t284/302/307) |
| real2_water_fall_1.mp4 | rooms 12.9-15.5 s (800x450) | eggplant (slot 0) walks into the west pool: Falling at 0.98 s (round 1 t592), Dead at 1.67 s (t633), splash ring |
| real2_water_fall_2.mp4 | rooms 30.6-33.0 s (800x450) | second walk-in from the north-west: Falling at 0.81 s (round 2 t495), Dead at 1.50 s (t536) |
