from photo_finder import labels


def test_label_path_is_safe_file_name(tmp_path):
    path = labels.label_path("Efes Ultra 2026 - FOTOĞRAFLAR", tmp_path)
    assert path == tmp_path / "efes_ultra_2026_fotograflar.csv"
    assert labels.label_path("***", tmp_path).name == "yaris.csv"


def test_save_and_load_roundtrip(tmp_path):
    path = tmp_path / "yaris.csv"
    assert labels.load_labels(path) == {}
    rows = {"b": {"file_id": "b", "folder": "CP1", "name": "2.jpg", "is_me": "0", "pool": "rastgele"},
            "a": {"file_id": "a", "folder": "", "name": "1.jpg", "is_me": "1", "pool": "aday"}}
    labels.save_labels(path, rows)
    assert labels.load_labels(path) == rows
    assert path.read_text().splitlines()[0] == "file_id,folder,name,is_me,pool"
    assert not path.with_suffix(".tmp").exists()


def test_pool_has_candidates_and_random_sample():
    all_ids = [f"p{i}" for i in range(50)]
    pool = labels.build_pool(["p1", "p2", "p2"], all_ids, n_random=10, seed="efes")
    kinds = dict(pool)
    assert {fid for fid, k in kinds.items() if k == labels.CANDIDATE} == {"p1", "p2"}
    assert sum(k == labels.RANDOM for k in kinds.values()) == 10
    assert len(pool) == 12  # p2 iki kez gelse de bir kez


def test_pool_is_repeatable_and_does_not_depend_on_order():
    ids = [f"p{i}" for i in range(50)]
    first = labels.build_pool(["p1"], ids, n_random=5, seed="efes")
    assert first == labels.build_pool(["p1"], list(reversed(ids)), n_random=5, seed="efes")
    assert first != labels.build_pool(["p1"], ids, n_random=5, seed="cesme")


def test_pool_when_few_photos_left():
    assert len(labels.build_pool(["a"], ["a", "b"], n_random=10)) == 2
