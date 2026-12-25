import numpy as np
import pytest

from photo_finder import database, search
from photo_finder.bibs import BibReading
from photo_finder.download import DriveFile
from photo_finder.faces import Face


def unit(*v):
    full = np.zeros(512, dtype=np.float32)
    full[:len(v)] = v
    return full / np.linalg.norm(full)


# Selfie ile yarıştaki yüzüm arasında açı ve ışık farkı var: SELFIE, EVENT'e 0.64 benziyor.
# SIDE de yarıştaki ben, başka bir açıdan. Selfie'ye hiç benzemiyor ama EVENT'e oldukça yakın.
SELFIE, EVENT, SIDE = unit(1, 0, 1.2), unit(1, 0, 0), unit(1, 0, -0.9)
STRANGER = unit(0, 1, 0)


def face(embedding, size=100):
    return Face(bbox=(0, 0, size, size), det_score=0.9, embedding=embedding)


@pytest.fixture
def conn():
    conn = database.connect(":memory:")
    database.save_photo(conn, DriveFile("finish", "f.jpg", ""), [BibReading("1234", 0.9)], [face(EVENT), face(STRANGER)])
    database.save_photo(conn, DriveFile("side", "s.jpg", ""), [], [face(SIDE)])
    database.save_photo(conn, DriveFile("other", "o.jpg", ""), [], [face(STRANGER)])
    return conn


ALL = ["finish", "side", "other"]


def test_expansion_finds_photo_the_selfie_misses(conn):
    before = {m.file_id for m in search.search(conn, ALL, reference=SELFIE)}
    assert before == {"finish"}

    reference, used = search.expand_reference(conn, ALL, SELFIE)
    assert used == 1
    assert np.isclose(np.linalg.norm(reference), 1.0)  # normalize edilmezse skorlar sessizce küçülür

    after = {m.file_id for m in search.search(conn, ALL, reference=reference)}
    assert after == {"finish", "side"}  # yabancı hâlâ gelmiyor


def test_no_seed_keeps_reference(conn):
    reference, used = search.expand_reference(conn, ["other"], SELFIE)
    assert used == 0 and reference is SELFIE


def scores(*values):
    return np.asarray(values, dtype=np.float32)


def test_seed_needs_bib_or_very_high_score():
    ids, sizes = ["a", "b", "c"], [100, 100, 100]
    # a: sadece yüz, eşiği geçiyor ama "çok yüksek" değil -> tohum değil
    # b: aynı skor ama numara da tutuyor -> tohum
    # c: numara yok ama skor çok yüksek -> tohum
    assert search.expansion_seeds(ids, sizes, scores(0.40, 0.40, 0.60), bib_ids={"b"}) == [2, 1]


def test_seed_skips_small_faces_and_takes_best_face_per_photo():
    ids, sizes = ["a", "a", "b"], [100, 100, 25]
    assert search.expansion_seeds(ids, sizes, scores(0.55, 0.70, 0.90), bib_ids=set()) == [1]


def test_seed_count_is_limited():
    ids = [str(i) for i in range(20)]
    seeds = search.expansion_seeds(ids, [100] * 20, scores(*np.linspace(0.5, 0.9, 20)), set(), max_seeds=3)
    assert seeds == [19, 18, 17]
