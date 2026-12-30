# The enemy's playstyle, counted over the rounds of a match (IDEAS row 153, D254)
Allen's words, 2026-12-30. A row is left out only if Allen says so. "Done" only when no row is open.

| # | Allen asked for | Status | Where / what is missing |
|---|---|---|---|
| 1 | "track this across rounds in a competition" (the behavior counts) | open | the match bot and the exam must keep counts between rounds; training must play several rounds in a row against the same enemy |
| 2 | "train an autoencoder on this behavior counts" | open | compared with the plain counts in D254, on saved games; for choosing the dash habit neither says anything (D254); in or out of the build is Allen's call |
| 3 | "pass the encoding to the model to kinda tell the model 'this is their playstyle'" | open | a new input, starting at zero so that today's bot plays the same at first |
| 4 | "do we have to do some model architecture differences to support this as well?" | open | a small layer (counts and time watched -> 2 to 4 numbers -> trunk); actor and critic |
| 5 | "since it seems harder for the bot to generalize across all bots, thinking it might be better to figure out the playstyle" | open | the test: same training with and without it, scored on bots it never met, over whole matches, round 1 against later rounds |
| 6 | "i dont want it to just beat, i want it to CRUSH them" | open | scored by how far it wins, not by how many bots it gets over 50 against: 90% or more of the rounds as the goal (my number, Allen may change it), and its worst bots shown |
| 7 | "if we just overfit a ton on each bot and just switched networks based on this playstyle input, we could crush everyone. but obviously we dont want to do that. but in theory, we should be able to play better with this. should we change architecture somehow?" | open | D255: one body, four extra heads mixed by the playstyle; first with the playstyle given |

Rules from before: never the enemy's name (D97, "i dont want it to predict which player"), and it must cope with a human who changes style in the middle.
