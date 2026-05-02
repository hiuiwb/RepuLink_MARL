from experiments.common.smoke import run_smoke


def test_service_game_semantics():
    summary = run_smoke("service_game")
    assert summary["bad_service_count"] == 3.0
    assert summary["dishonest_rating_count"] == 0.0
    assert summary["malicious_reporting_count"] == 0.0

