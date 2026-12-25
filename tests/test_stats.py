from photo_finder import stats


def test_histogram_puts_values_in_ranges_and_last_is_open():
    rows = stats.histogram([0.1, 0.25, 0.3, 0.9, 5], [0, 0.2, 0.4])
    assert rows == [("0-0.2", 1), ("0.2-0.4", 2), ("0.4+", 2)]


def test_bar_chart_handles_empty_and_zero():
    assert stats.bar_chart([("a", 0), ("b", 0)]).count("█") == 0
    assert stats.bar_chart([]) == ""


def test_per_photo_counts_includes_photos_without_records():
    counts = stats.per_photo_counts(["a", "a", "b"], ["a", "b", "c"])
    assert counts == {"a": 2, "b": 1, "c": 0}


def test_top_bibs_counts_each_photo_once_and_respects_confidence():
    readings = [("p1", "42", 0.9), ("p1", "42", 0.8), ("p2", "42", 0.9), ("p3", "7", 0.9), ("p4", "99", 0.1)]
    assert stats.top_bibs(readings, min_confidence=0.5) == [("42", 2), ("7", 1)]


def test_score_summary():
    summary = stats.score_summary([0.1, 0.2, 0.5, 0.6], threshold=0.4)
    assert summary["photos"] == 4 and summary["above"] == 2 and summary["max"] == 0.6
    assert stats.score_summary([], 0.4)["photos"] == 0
