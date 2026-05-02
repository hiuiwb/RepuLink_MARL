from experiments.common.smoke import run_smoke


def test_reporting_game_semantics():
    summary = run_smoke("reporting_game")
    assert summary["dishonest_rating_count"] == 2.0
    assert summary["malicious_reporting_count"] == 2.0
    assert summary["bad_service_count"] == 0.0

