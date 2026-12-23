# Real game: what happens between rounds

Source: the decompiled `Assembly-CSharp.dll` (GameManager, UIMenuRoundEnd, UIScoreRow, UIScorePoint,
UIMenuRoundTitles, UICircleWipe, UIMenuMatchEnd, UIMatchEndPlayer). All timings below are in the code.
Values marked *(prefab)* are stored in the Unity scene/prefab data rather than in code, so they still
have to be measured from footage or ripped assets. This is the spec for the viewer's watch-party mode.

## 1. Last kill → round over
1. On every death `CheckPlayersLeftStanding` restarts: wait **0.15 s**, kill remaining decoys, then wait **1.3 s**
   (the winner keeps moving and celebrating; simultaneous trades can still resolve).
2. If ≤ 1 opponent is still standing: round-end music sting; the last player standing gets **+1 point**
   (survival victory). Anyone reaching `score_goal` is added to `matchWinners`.
3. `EndRound`: time scale → 0 (the world freezes), gameplay HUD hidden.

## 2. Circle wipe onto the winner
- `transitionCircleWipe.TransitionIn(target = last player standing)`: an iris closes **onto the winner's screen
  position**, re-tracked every frame. Radius = `screenWidth − screenWidth·curve(progress)`.
  Duration `wipeInTime` and `progressCurve` are *(prefab)*. With no single survivor (draw), it closes on the screen centre.
- Then time scale → 1 and the RoundEnd menu is pushed.

## 3. Round-end scoreboard (UIMenuRoundEnd)
- Canvas fades in over **0.4 s**. Behind it, the round's replay loops at **50% alpha** (it fades in at 0.5 alpha/s;
  holding a button raises it to 0.8 and hides the board).
- One row per player in player order: character portrait (idle sprite) on a light tint of the character colour,
  border = colour with brightness −0.28 and saturation −0.1, empty pips = a darker shade, filled pips = the light shade.
  Each row has `score_goal` pips.
- After **0.2 s** every row tallies **in order**. Each new point: wait **0.4 s**, the row punch-rotates 0.5–1.5° over
  0.35 s, the pip fills (scale 1.3 → eases back from 0.5 with OutBack over 0.3 s), `add_point` sound, a particle burst
  in the row colour at the pip.
- If that point wins the match: every other row fades to **50% alpha** and scales to **0.9** over 0.2 s, and the winner gets
  a crown, plus the winning-point and match-win sounds.
- Then 0.2 s + 0.2 s, the replay starts, 0.2 s, and the **crown moves**: rows that are no longer top lose the crown
  (scale-out with InBack, 0.2 s) and the new leader(s) gain it (scale from 0.3, OutSine, 0.2 s). No crown when more than half the rows tie.
  If the crown moved, there's a 0.6 s pause. Then the Continue button appears (bridge: `continue_round`).

## 4. Continue → next map
- Match not won: `LoadNextRound` loads the next level in the playlist (loading spinner), then `PrepareRound`, then `StartRound`.
- Match won: the MatchEnd menu (§6) replaces this.
- A tie at the goal sets `tieBreaker`: next round only the tied players spawn, with the titles "TIE BREAKER" and "FIRST KILL WINS".

## 5. Round start (StartRoundSequence)
1. The circle wipe **opens** from the centre (`TransitionOut`, *(prefab)* `wipeOutTime`).
2. After 0.1 s, players spawn **one at a time**: the **score leader spawns first** (with a happy face), then the rest
   in order. Each spawn: `GetReady()` (spawn-in animation), wait **0.4 s** (0.35 s with more than 4 players), show the bot's
   player-ID tag, hide it after 0.7 s, then the powerup bar for 0.1 s per icon.
3. First round of a match only: the CONTROLS/instructions panel (bridge `continue_round` dismisses it).
4. Titles: **"READY"** for 1.0 s, then **"GO"** (players are released as GO appears), "GO" hides after 0.7 s.
   Title pop-in: scale from 0.5 to 1 with OutBack over 0.15 s, font size 140.
5. `gameState = Playing`, `player.Go()` for everyone, powerup spawning starts.

## 6. Match end (UIMenuMatchEnd)
- Background = the last replay frame at reduced alpha. Title pops (scale from 0.25, OutBack 0.33 s, punch-rotate 1–3°),
  holds 1.0 s, then slides to y=0 over 0.5 s (InOutExpo).
- Players appear one by one (scale from 0.5, OutBack 0.2 s, punch 2–4°, fade in 0.15 s); the winner reveal has its own
  sound; then award tiles pop in one at a time, 0.2 s apart.

## In the viewer
`viewer/src/roundScreens.ts` implements all of this; the prefab values it needs (wipe curves, layout, sizes, spawn-in
times) are written there and were checked against a filmed match. To film the real game again, record it with the game window in the foreground: Unity stops sending ticks when the window loses focus. To record,
drive `start_match {"showcase": false}` and press Continue with `continue_round` (see `recorder/scenarios/director.py`).
