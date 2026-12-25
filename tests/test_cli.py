import pytest

from photo_finder import cli, database
from photo_finder.bibs import BibReading
from photo_finder.download import DriveFile


@pytest.fixture
def index(tmp_path, monkeypatch):
    """CLI gerçek veritabanı yerine geçici bir dosya kullansın."""
    path = tmp_path / "photos.db"
    conn = database.connect(path)
    database.save_photo(conn, DriveFile("p1", "1.jpg", "21K/Finish"), [BibReading("1234", 0.9)], [])
    database.save_photo(conn, DriveFile("p2", "2.jpg", "10K"), [BibReading("1234", 0.9)], [])
    # aynı numara iki ayrı yarışta: p1 Efes'te, p2 Çeşme'de
    database.save_source(conn, "EFES", "Efes Ultra 2026", [DriveFile("p1", "1.jpg", "21K/Finish")])
    database.save_source(conn, "CESME", "Çeşme Yarı Maratonu", [DriveFile("p2", "2.jpg", "10K")])
    real_connect = database.connect
    monkeypatch.setattr(database, "connect", lambda *a, **k: real_connect(path))
    return path


def test_search_by_bib(index, capsys):
    assert cli.main(["search", "--bib", "1234"]) == 0
    out = capsys.readouterr().out
    assert "2 eşleşme" in out and "21K/Finish/1.jpg" in out


def test_search_respects_folder_filter(index, capsys):
    cli.main(["search", "--bib", "1234", "--folders", "21 k"])
    out = capsys.readouterr().out
    assert "1 eşleşme" in out and "10K" not in out


def test_search_needs_bib_or_selfie(index):
    with pytest.raises(SystemExit, match="--bib"):
        cli.main(["search"])


def test_stats_runs(index, capsys):
    assert cli.main(["stats"]) == 0
    out = capsys.readouterr().out
    assert "2 fotoğraf" in out and "1234: 2 fotoğraf" in out


def test_api_key_from_env(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "abc")
    assert cli.load_api_key() == "abc"


def test_search_limited_to_one_race(index, capsys):
    cli.main(["search", "--bib", "1234", "--source", "cesme"])  # Türkçe karaktersiz yazılsa da bulunmalı
    out = capsys.readouterr().out
    assert "1 eşleşme" in out and "10K/2.jpg" in out


def test_unknown_source_exits(index):
    with pytest.raises(SystemExit, match="kayıtlı link yok"):
        cli.main(["search", "--bib", "1234", "--source", "istanbul"])


def test_sources_lists_links(index, capsys):
    assert cli.main(["sources"]) == 0
    out = capsys.readouterr().out
    assert "Efes Ultra 2026" in out and "drive.google.com/drive/folders/CESME" in out
