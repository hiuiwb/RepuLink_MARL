from experiments.common.smoke import run_smoke


def test_full_game_semantics():
    summary = run_smoke("full_game")
    assert summary["bad_service_count"] == 3.0
    assert summary["dishonest_rating_count"] == 2.0
    assert summary["mean_rater_penalty"] > 0.0

