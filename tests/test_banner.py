import pytest

from photo_finder import config, database, search
from photo_finder.bibs import BibReading
from photo_finder.download import DriveFile


@pytest.mark.parametrize("n_with, n_photos, expected", [
    (321, 3292, True),    # ilk yarıştaki "04"
    (148, 3292, True),    # "8365", %4.5
    (68, 3292, False),    # "66", %2, bir koşucu olabilir
    (10, 100, False),     # küçük bir klasörde %10 ama sadece 10 fotoğraf
    (30, 1000, True),     # iki sınırın tam üstü
    (29, 100, False),
    (0, 0, False),
])
def test_is_banner(n_with, n_photos, expected):
    assert search.is_banner(n_with, n_photos) is expected


@pytest.fixture
def conn():
    """200 fotoğraf: hepsinde finiş takındaki "2026" yazısı, 5'inde benim numaram 1234."""
    conn = database.connect(":memory:")
    for i in range(200):
        bibs = [BibReading("2026", 0.9)] + ([BibReading("1234", 0.9)] if i < 5 else [])
        database.save_photo(conn, DriveFile(f"p{i}", f"{i}.jpg", ""), bibs, [])
    return conn


ALL = [f"p{i}" for i in range(200)]


def test_banner_number_is_ignored(conn):
    assert search.search(conn, ALL, bib="2026") == []
    assert search.banner_share(conn, ALL, "2026") == 1.0


def test_real_bib_still_found(conn):
    assert {m.file_id for m in search.search(conn, ALL, bib="1234")} == {f"p{i}" for i in range(5)}
    assert search.banner_share(conn, ALL, "1234") is None


def test_banner_depends_on_selection(conn):
    # 20 fotoğraflık bir seçimde 2026 hâlâ her yerde ama 30 fotoğraf sınırının altında, numara sayılıyor
    assert len(search.search(conn, ALL[:20], bib="2026")) == 20
    assert config.BANNER_MIN_PHOTOS > 20
