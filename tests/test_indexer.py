import time

from photo_finder.indexer import prefetch


def test_prefetch_keeps_order_even_if_finishing_out_of_order():
    def slow_for_small(x):
        time.sleep(0.05 if x < 3 else 0)
        return x * 10

    assert list(prefetch(range(6), slow_for_small, workers=3)) == [(i, i * 10) for i in range(6)]


def test_prefetch_returns_errors_instead_of_crashing():
    def fail_on_two(x):
        if x == 2:
            raise ValueError("bozuk")
        return x

    results = dict(prefetch(range(4), fail_on_two, workers=2))
    assert isinstance(results[2], ValueError)
    assert results[3] == 3


def test_plan_scan_runs_only_missing_steps():
    from photo_finder.download import DriveFile
    from photo_finder.indexer import plan_scan
    new, faces_only, complete = DriveFile("n", "n.jpg", ""), DriveFile("f", "f.jpg", ""), DriveFile("c", "c.jpg", "")
    status = {"f": (False, True), "c": (True, True)}
    # yarış modunda yeni fotoğraf iki adımdan geçer, normal modda taranmış olan sadece OCR'dan, bitmiş olan hiç
    assert plan_scan([new, faces_only, complete], status, with_ocr=True) == [(new, True, True), (faces_only, True, False)]
    # normal modda OCR hiç istenmiyor
    assert plan_scan([new, faces_only, complete], status, with_ocr=False) == [(new, False, True)]
