from experiments.common.smoke import run_smoke


def test_reporting_accountability_semantics():
    summary = run_smoke("reporting_accountability_game")
    assert summary["dishonest_rating_count"] == 2.0
    assert summary["mean_report_reliability"] < 1.0
    assert summary["mean_rater_penalty"] == 0.0
