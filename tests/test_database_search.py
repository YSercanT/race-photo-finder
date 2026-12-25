import numpy as np
import pytest

from photo_finder import database, search
from photo_finder.bibs import BibReading
from photo_finder.download import DriveFile
from photo_finder.faces import Face


def unit(v):
    v = np.zeros(512, dtype=np.float32) + np.asarray(v + [0] * (512 - len(v)), dtype=np.float32)
    return v / np.linalg.norm(v)


ME, OTHER = unit([1, 0]), unit([0, 1])


def face(embedding, size=100):
    return Face(bbox=(0, 0, size, size), det_score=0.9, embedding=embedding)


@pytest.fixture
def conn():
    conn = database.connect(":memory:")
    # p1'de numaram da yüzüm de var, p2'de sadece numaram (düşük güvenle), p3'te sadece yüzüm, p4'te başka biri
    # x seçili olmayan bir fotoğraf, aramaya hiç girmemeli
    database.save_photo(conn, DriveFile("p1", "1.jpg", "CP1"), [BibReading("1234", 0.9)], [face(ME)])
    database.save_photo(conn, DriveFile("p2", "2.jpg", "CP1"), [BibReading("1234", 0.3)], [])
    database.save_photo(conn, DriveFile("p3", "3.jpg", "CP2"), [], [face(OTHER), face(ME)])
    database.save_photo(conn, DriveFile("p4", "4.jpg", "CP2"), [BibReading("999", 0.9)], [face(OTHER)])
    database.save_photo(conn, DriveFile("x", "x.jpg", ""), [BibReading("1234", 0.9)], [face(ME)])
    # p5'te önde başkası var, ben arkada küçük kalmışım
    database.save_photo(conn, DriveFile("p5", "5.jpg", "Start"), [], [face(OTHER, 300), face(ME, 25)])
    return conn


SELECTED = ["p1", "p2", "p3", "p4", "p5"]


def ids(matches):
    return [m.file_id for m in matches]


def test_embedding_roundtrip(conn):
    file_ids, sizes, embeddings = database.load_faces(conn, SELECTED)
    assert sorted(file_ids) == ["p1", "p3", "p3", "p4", "p5", "p5"]
    assert sorted(sizes) == [25, 100, 100, 100, 100, 300]
    assert embeddings.shape == (6, 512) and embeddings.dtype == np.float32


def test_resave_replaces_old_results(conn):
    database.save_photo(conn, DriveFile("p1", "1.jpg", "CP1"), [], [])
    assert search.search(conn, SELECTED, bib="1234", ocr_min_confidence=0.5) == []


def test_bib_search_filters_confidence_at_query_time(conn):
    assert ids(search.search(conn, SELECTED, bib="1234", ocr_min_confidence=0.5)) == ["p1"]
    assert sorted(ids(search.search(conn, SELECTED, bib="1234", ocr_min_confidence=0.2))) == ["p1", "p2"]


def test_face_search_uses_best_face_in_photo(conn):
    assert sorted(ids(search.search(conn, SELECTED, reference=ME, face_threshold=0.5, min_face_size=40))) == ["p1", "p3"]


def test_combined_ranking_both_first(conn):
    result = search.search(conn, SELECTED, bib="1234", reference=ME, face_threshold=0.5, ocr_min_confidence=0.2,
                           min_face_size=40)
    assert ids(result)[0] == "p1"
    assert set(ids(result)) == {"p1", "p2", "p3"}


def test_processed_ids_only_reports_given_photos(conn):
    assert database.processed_ids(conn, ["p1", "x", "never_scanned"]) == {"p1", "x"}


def test_scope_handles_many_ids(conn):
    many = SELECTED + [f"fake{i}" for i in range(40_000)]  # SQLite'ın parametre sınırını aşıyor
    assert ids(search.search(conn, many, bib="1234", ocr_min_confidence=0.5)) == ["p1"]


def test_background_face_found_only_when_small_faces_included(conn):
    without = search.search(conn, SELECTED, reference=ME, face_threshold=0.5, min_face_size=40)
    assert "p5" not in ids(without)
    with_bg = search.search(conn, SELECTED, reference=ME, face_threshold=0.5, min_face_size=20)
    p5 = next(m for m in with_bg if m.file_id == "p5")
    assert p5.face_score == pytest.approx(1.0)  # eşleşen öndeki yabancı değil, arkadaki ben
    assert p5.face_size == 25


def test_bib_only_match_has_no_face_info(conn):
    (match,) = search.search(conn, SELECTED, bib="1234", ocr_min_confidence=0.5)
    assert match.face_score is None and match.face_size is None


def test_old_connection_does_not_block_writes(tmp_path):
    """Streamlit her yenilemede yeni bağlantı açıyor, eskisi açık kalıyor. Okuma yapmış eski bir
    bağlantı yenisinin yazmasını kilitlememeli. Eskiden burada 'database is locked' alıyorduk."""
    path = tmp_path / "index.db"
    old = database.connect(path)
    database.processed_ids(old, ["p1"])  # önceki yenileme okudu ve bağlantıyı açık bıraktı
    new = database.connect(path, timeout=0.5)
    database.save_photo(new, DriveFile("p1", "1.jpg", ""), [BibReading("1234", 0.9)], [])
    assert database.processed_ids(old, ["p1"]) == {"p1"}


def test_together_returns_photos_with_everyone_in_first_persons_order():
    me = [search.Match("a", True, 0.9), search.Match("b", False, 0.5), search.Match("c", False, 0.4)]
    partner = [search.Match("c", False, 0.7), search.Match("a", False, 0.6)]
    assert search.together({"ben": me, "nisanlim": partner}) == ["a", "c"]
    assert search.together({"ben": me}) == []
    assert search.together({"ben": me, "nisanlim": partner, "arkadas": [search.Match("x", True)]}) == []


def test_scan_modes_track_steps_separately(tmp_path):
    conn = database.connect(tmp_path / "steps.db")
    photo = DriveFile("p", "p.jpg", "")
    database.save_photo(conn, photo, None, [face(ME)])          # normal mod, sadece yüz
    assert database.processed_ids(conn, ["p"], with_ocr=False) == {"p"}
    assert database.processed_ids(conn, ["p"], with_ocr=True) == set()
    database.save_photo(conn, photo, [BibReading("42", 0.9)], None)  # sonra yarış modu, sadece OCR
    assert database.processed_ids(conn, ["p"], with_ocr=True) == {"p"}
    assert len(database.load_faces(conn, ["p"])[0]) == 1        # yüzler silinmemiş olmalı


def test_old_database_is_migrated_as_fully_scanned(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript("CREATE TABLE photos (file_id TEXT PRIMARY KEY, name TEXT NOT NULL, folder TEXT NOT NULL);"
                      "INSERT INTO photos VALUES ('p', 'p.jpg', '');")
    old.commit(); old.close()
    conn = database.connect(path)
    assert database.scan_status(conn, ["p"]) == {"p": (True, True)}


def test_all_photos_lists_index(conn):
    photos = database.all_photos(conn)
    assert {p.id for p in photos} == set(SELECTED) | {"x"}
    assert DriveFile("p1", "1.jpg", "CP1") in photos


def test_load_bibs_returns_every_reading_in_scope(conn):
    assert sorted(database.load_bibs(conn, ["p1", "p2"])) == [("p1", "1234", 0.9), ("p2", "1234", 0.3)]


def test_save_source_records_link_and_scan_progress(conn):
    files = [DriveFile("p1", "1.jpg", ""), DriveFile("new", "n.jpg", "")]  # new henüz taranmadı
    database.save_source(conn, "FOLDER1", "Efes Ultra", files)
    (src,) = database.list_sources(conn)
    assert (src.name, src.n_photos, src.n_scanned) == ("Efes Ultra", 2, 1)
    assert src.link == "https://drive.google.com/drive/folders/FOLDER1"
    assert database.source_file_ids(conn, ["FOLDER1"]) == {"p1", "new"}


def test_relisting_source_updates_it(conn):
    database.save_source(conn, "F", "Eski ad", [DriveFile("p1", "1.jpg", ""), DriveFile("p2", "2.jpg", "")])
    first_seen = database.list_sources(conn)[0].first_seen
    database.save_source(conn, "F", "Yeni ad", [DriveFile("p3", "3.jpg", "")])  # Drive'da fotoğraflar değişmiş
    (src,) = database.list_sources(conn)
    assert (src.name, src.n_photos, src.first_seen) == ("Yeni ad", 1, first_seen)
    assert database.source_file_ids(conn, ["F"]) == {"p3"}
    assert database.source_file_ids(conn, []) == set()
