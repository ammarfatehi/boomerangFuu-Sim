# Real-game 60 fps clips (LevelRooms, 1600x900)

Recorded via BfuBridge scripted control (`recorder/scenarios/director.py`). The mp4s are gitignored (game footage), so they exist only on this Mac. Times are seconds into each clip. Event logs and tick-to-video maps: `director_log_{showcase,powerups,fall}.json`. Recordings: `recordings/scripted_showcase_*`, `recordings/scripted_powerups/`, `recordings/scripted_fall*`.

| clip | action at | notes |
|---|---|---|
| real_dash.mp4 | 0.55 s | dash to the right (+x), lands about 0.3 s later |
| real_slash_armed.mp4 | 0.47 s | armed slash to the left |
| real_aim_charge_1s_throw.mp4 | aim 0.45 s, release 1.45 s | 1 s hold, facing south |
| real_throw_charge_series.mp4 | first aim at 0.47 s | 16 throws: holds of 1, 18, 36 and 60 ticks × directions E, N, W, S. Exact times are in director_log_showcase.json (subtract 24.6 s) |
| real_stun_parry_clash.mp4 | 0.49 s | simultaneous slashes cause a clash; both stunned for 0.4 s with pushback |
| real_disc_kill_sliced.mp4 | 0.8 s | slot 0 killed by a thrown disc (sliced) |
| real_victory_pose.mp4 / _2 | whole clip | end-of-round victory pose |
| real_spawn_round_start.mp4 / _2 | about 0.5 s | next-round spawn-in |
| real_fall_into_water.mp4 | fall starts about 1.4 s | (fall scenario, carrot) |
| real_fall_into_water_2.mp4 | fall starts 0.73 s, dead at 1.41 s | (showcase round 2) |
| real_book_idle_pickup.mp4 | book visible from 0.7 s, picked up (explosive) at 2.7 s | powerups match round 8 |
| real_shield_on_spawn_and_break.mp4 | shields from round start, break at 3.2 s and 3.4 s | the shield powerup is on at spawn |
| real_explosion_kill.mp4 | explosion at about 0.7 s (burnt) | round 8 |
| real_explosion_kill_2.mp4 | about 0.67 s | round 9 |
| real_disc_landing.mp4 | Free at 0.26 s, Dropped at 0.71 s | disc lands on the ground |

Full source videos: real_showcase.mp4, real_powerups.mp4, real_fall_spawn_victory.mp4.
