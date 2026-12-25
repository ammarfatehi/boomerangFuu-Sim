"""bfu_sim.scoring follows the real game's DeathMatch (Kills) rules from GameManager.cs."""

from bfu_sim.scoring import DeathMatchScore


def kill(k, v, cause="slash"):
    return {"type": "kill", "killer_id": k, "victim_id": v, "cause": cause}


def test_sole_scorer_ends_match_at_once_when_nobody_else_can_catch_up():
    s = DeathMatchScore(3, 2)
    s.points = [1, 0, 0]
    assert s.process_events([kill(0, 1)], [True, True, True], [True] * 3)
    assert s.over and s.champion == 0


def test_round_plays_on_while_another_player_could_still_reach_the_goal():
    s = DeathMatchScore(4, 10)
    s.points = [9, 9, 0, 0]
    # A reaches 10, but B (9) plus 2 opponents still standing could too: no early end
    assert not s.process_events([kill(0, 2)], [True, True, True, True], [True] * 4)
    assert s.winners == [0] and not s.over


def test_both_reach_the_goal_the_same_tick_goes_to_a_tiebreaker_round():
    s = DeathMatchScore(4, 10)
    s.points = [9, 9, 0, 0]
    assert not s.process_events([kill(0, 2), kill(1, 3)], [True] * 4, [True] * 4)
    assert s.winners == [0, 1]
    s.end_round(None)  # A and B both alive -> round ends on time / sudden death
    assert not s.over and s.tiebreaker and s.round_seats() == [0, 1]
    # tiebreaker: first kill wins outright
    assert s.process_events([kill(1, 0)], [True, True, False, False], [True, True, False, False])
    assert s.over and s.champion == 1


def test_higher_score_beats_an_earlier_winner_at_round_end():
    s = DeathMatchScore(3, 2)
    s.points = [1, 1, 0]
    s.process_events([kill(0, 2)], [True] * 3, [True] * 3)  # A: 2, B could still reach 2
    assert not s.over
    s.points[1] = 3  # B overtakes later in the round
    s.winners.append(1)
    s.end_round(1)
    assert s.over and s.champion == 1


def test_tiebreaker_last_one_standing_wins_and_a_double_death_is_a_shared_win():
    s = DeathMatchScore(3, 1)
    s.winners, s.tiebreaker, s.points = [0, 1], True, [1, 1, 0]
    s.process_events([kill(None, 1, "sudden_death")], [True, True, False], [True, True, False])
    assert s.suicides == [0, 0, 0]  # suicides don't count in the tiebreaker
    s.end_round(0)
    assert s.champion == 0
    d = DeathMatchScore(3, 1)
    d.winners, d.tiebreaker, d.points = [0, 1], True, [1, 1, 0]
    d.end_round(None)
    assert d.over and d.champion is None and d.winners == [0, 1]


def test_zone_death_is_a_suicide_but_a_lone_fall_is_free():
    s = DeathMatchScore(3, 5)
    s.points = [2, 2, 0]
    s.process_events([kill(None, 0, "sudden_death")], [True] * 3, [True] * 3)
    s.process_events([kill(None, 1, "water")], [False, True, True], [False, True, True])
    assert s.scores == [1, 2, 0]


def test_pushed_into_the_water_or_zone_scores_for_the_pusher():
    s = DeathMatchScore(3, 5)
    s.process_events([kill(2, 0, "water"), kill(2, 1, "out_of_bounds")], [True] * 3, [True] * 3)
    assert s.scores == [0, 0, 2]


def test_suicide_drops_a_qualified_player_and_scores_never_go_negative():
    s = DeathMatchScore(4, 2)
    s.points = [1, 1, 0, 0]
    s.process_events([kill(0, 2)], [True] * 4, [True] * 4)  # A on 2; B could still reach 2
    assert s.winners == [0]
    s.process_events([kill(None, 0, "out_of_bounds")], [True, True, False, True], [True, True, False, True])
    assert s.winners == [] and s.scores[0] == 1
    s.process_events([kill(None, 3, "out_of_bounds")], [False, True, False, True], [False, True, False, True])
    assert s.scores[3] == -1
    s.end_round(1)
    assert s.scores[3] == 0 and not s.over


def test_survival_scores_a_point_per_round_won():
    s = DeathMatchScore(3, 2, "survival")
    s.process_events([kill(0, 1)], [True] * 3, [True] * 3)
    assert s.scores == [0, 0, 0]
    s.end_round(0)
    s.end_round(0)
    assert s.over and s.champion == 0


def test_four_points_behind_starts_with_a_shield():
    s = DeathMatchScore(3, 10)
    s.points = [5, 1, 2]
    assert s.shielded_seats() == [1]


def test_env_gives_the_catch_up_shield():
    from bfu_sim.env import BoomerangFuEnv

    env = BoomerangFuEnv(arena_id="rooms", active_players=3)
    env.reset(seed=1, options={"shield_seats": [2]})
    assert [bool(p["shield"]) for p in env.get_snapshot()["players"][:3]] == [False, False, True]


def test_leader_drops_in_first_only_while_clearly_ahead():
    s = DeathMatchScore(4, 5)
    assert s.leader() is None  # nobody has scored
    s.points = [1, 3, 3, 0]
    assert s.leader() == 1  # two of four share the lead: the first of them
    s.points = [3, 3, 3, 0]
    assert s.leader() is None
    two = DeathMatchScore(2, 5)
    two.points = [0, 2]
    assert two.leader() is None


def test_sheet_keeps_points_and_suicides_apart():
    s = DeathMatchScore(4, 5)
    s.process_events([kill(0, 1), kill(0, 2), kill(None, 0, "out_of_bounds")], [True] * 4, [False] * 4)
    sheet = s.sheet()
    assert (sheet["points"][0], sheet["suicides"][0], sheet["scores"][0]) == (2, 1, 1)
    assert sheet["score_goal"] == 5 and not sheet["survival"]
