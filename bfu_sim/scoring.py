"""Real-game free-for-all scoring: DeathMatch with the Kills victory condition (the game default).

Mirrors GameManager.cs (decompiled) so sim matches score and end exactly like the real game:

* AddPlayerKill (GameManager.cs:2446): a kill by another player is +1 point. Reaching the goal adds
  the player to ``matchWinners``. The match ends *immediately* only when that player is the sole
  winner, nobody else still alive could reach the goal this round (PlayerCouldWinDeathMatchThisRound:
  their score + opponents still standing >= goal), and the scorer is alive (not falling / on fire /
  frozen). Otherwise the round plays out.
* Who gets the kill: Player.Die (Player.cs:3382) credits ``killer``, which a body bump (2.5 s) or a
  moving wall's owner (1.5 s) sets, so pushing someone into water or the zone is a kill. The sim
  carries that in the kill event's ``killer_id``.
* A death with no credited killer: a fall (water / cliff) costs nothing (AddPlayerDeath); any other
  self death (the zone / out of bounds, own squish, own explosion) is a suicide, -1 (AddPlayerSuicide),
  which can drop a player back out of ``matchWinners``.
* EndRound (GameManager.cs:2615): PreventNegativeScores floors each score at 0, then if several
  players reached the goal only those with the top score stay winners (RemoveLosingMatchWinners).
* Still several winners -> a tiebreaker round (UIMenuRoundEnd.ContinueToNextRound) with only the
  tied players: the first kill wins the match outright; otherwise the last one standing wins. Suicides
  don't count during it. After the tiebreaker the match is over even if it was a draw (co-winners).
"""

from __future__ import annotations

from typing import Iterable, Sequence

AUTOBALANCE_POINTS = 4
FALL_CAUSES = frozenset({"water", "cliff"})


class DeathMatchScore:
    def __init__(self, n: int, goal: int, victory: str = "kills") -> None:
        self.n = int(n)
        self.survival = victory == "survival"  # VictoryCondition.Survival: a point per round won
        self.goal = max(1, int(goal))
        self.points = [0] * self.n
        self.suicides = [0] * self.n
        self.winners: list[int] = []  # GameManager.matchWinners, in the order they qualified
        self.tiebreaker = False
        self.over = False

    # ------------------------------------------------------------------ queries
    def net(self, i: int) -> int:
        return self.points[i] - self.suicides[i]

    @property
    def scores(self) -> list[int]:
        """The score the game shows (Points - Suicides)."""
        return [self.net(i) for i in range(self.n)]

    def round_seats(self) -> list[int]:
        """Seats that play the next round (only the tied leaders in a tiebreaker)."""
        return sorted(self.winners) if self.tiebreaker else list(range(self.n))

    def shielded_seats(self) -> list[int]:
        """Seats that start the next round with a shield: MatchSettings.autoBalance (on by default)
        gives one to anyone 4+ points behind the leader (GameManager.cs:3730, Player.SpawnIn), with
        powerups on or off."""
        top = max(self.scores, default=0)
        return [i for i in self.round_seats() if self.net(i) <= top - AUTOBALANCE_POINTS]

    def leader(self) -> int | None:
        """Who drops in first and looks pleased about it: the first seat that is in the lead (GameManager.IsLeadingPlayer:
        3+ players, a score above 0, and no more than half of them sharing it)."""
        top = max(self.scores)
        ahead = [i for i in range(self.n) if self.net(i) == top]
        return ahead[0] if self.n >= 3 and top > 0 and len(ahead) <= self.n / 2 else None

    def sheet(self) -> dict[str, object]:
        """What the viewer's score screens need (UIScoreRow counts points and suicides separately)."""
        return {"points": list(self.points), "suicides": list(self.suicides), "scores": self.scores,
                "winners": list(self.winners), "survival": self.survival, "score_goal": self.goal}

    @property
    def champion(self) -> int | None:
        return self.winners[0] if self.over and len(self.winners) == 1 else None

    def _could_win_this_round(self, p: int, alive: Sequence[bool]) -> bool:
        if not alive[p]:
            return False
        opp_standing = sum(1 for q in range(self.n) if q != p and alive[q])
        return self.net(p) + opp_standing >= self.goal

    # ------------------------------------------------------------------ events
    def on_death(self, victim: int, killer: int | None, cause: str | None,
                 alive: Sequence[bool], can_celebrate: Sequence[bool]) -> bool:
        """Apply one death. ``alive`` = standing (not dead; falling counts) right after this death;
        ``can_celebrate[k]`` = k alive, not falling, not on fire or frozen. Returns True when the match
        ends right now (the caller stops the round)."""
        if self.over:
            return True
        if self.survival:  # kills and suicides only score under VictoryCondition.Kills
            return False
        if killer is not None and 0 <= killer < self.n and killer != victim:
            self.points[killer] += 1
            if self.tiebreaker:
                self.winners = [killer]
                self.over = True
                return True
            if self.net(killer) >= self.goal and killer not in self.winners:
                self.winners.append(killer)
                if (len(self.winners) == 1 and can_celebrate[killer]
                        and not any(self._could_win_this_round(p, alive) for p in range(self.n) if p != killer)):
                    self._end_round()
                    self.over = True
                    return True
            return False
        if cause in FALL_CAUSES or self.tiebreaker:
            return False
        self.suicides[victim] += 1
        if victim in self.winners and self.net(victim) < self.goal:
            self.winners.remove(victim)
        return False

    def process_events(self, events: Iterable[dict], alive_before: Sequence[bool],
                       celebrate: Sequence[bool]) -> bool:
        """Feed one sim tick's events (deaths are applied in event order, as Player.Die runs)."""
        alive = list(alive_before)
        for ev in events:
            if ev.get("type") != "kill":
                continue
            v = ev.get("victim_id")
            if not isinstance(v, int) or not 0 <= v < self.n or not alive[v]:
                continue
            alive[v] = False
            k = ev.get("killer_id")
            cel = [bool(celebrate[i]) and alive[i] for i in range(self.n)]
            if self.on_death(v, k if isinstance(k, int) else None, ev.get("cause"), alive, cel):
                return True
        return False

    def end_round(self, last_standing: int | None) -> None:
        """CheckPlayersLeftStanding + EndRound + the round-end screen's Continue."""
        if self.over:
            return
        if self.survival and last_standing is not None:  # CheckPlayersLeftStanding (GameManager.cs:2852)
            self.points[last_standing] += 1
            if self.points[last_standing] >= self.goal and last_standing not in self.winners:
                self.winners.append(last_standing)
        if self.tiebreaker and last_standing is not None and last_standing in self.winners:
            self.winners = [last_standing]
        self._end_round()
        if len(self.winners) == 1 or self.tiebreaker:
            self.over = True
        elif len(self.winners) > 1:
            self.tiebreaker = True

    def _end_round(self) -> None:
        for i in range(self.n if not self.survival else 0):  # PreventNegativeScores
            if self.points[i] < self.suicides[i]:
                self.suicides[i] = self.points[i]
        if len(self.winners) > 1:  # RemoveLosingMatchWinners
            top = max(self.net(i) for i in self.winners)
            self.winners = [i for i in self.winners if self.net(i) >= top]
