"""Tarama sonuçlarını SQLite'a yazma ve okuma.

Her şey fotoğrafın Drive ID'sine göre tutuluyor, hangi linkten ya da yarıştan geldiği önemli
değil. Böylece aynı fotoğraf iki kez taranmıyor, klasör seçimi değişse de eski taramalar boşa gitmiyor.

Sonuçları eşik uygulamadan saklıyoruz, eşikleri arama sırasında uyguluyoruz. Eşik değişince
yeniden taramaya gerek kalmıyor.
"""

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from photo_finder import config
from photo_finder.bibs import BibReading
from photo_finder.download import DriveFile
from photo_finder.faces import Face

EMBEDDING_DIM = 512

SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (
    file_id    TEXT PRIMARY KEY,    -- Drive'daki dosya ID'si
    name       TEXT NOT NULL,
    folder     TEXT NOT NULL,       -- alt klasör, örneğin fotoğrafçı ya da nokta adı
    ocr_done   INTEGER NOT NULL DEFAULT 0,  -- numara okundu mu, normal modda bu adım atlanıyor
    faces_done INTEGER NOT NULL DEFAULT 0   -- yüzler çıkarıldı mı
);
CREATE TABLE IF NOT EXISTS bibs (
    file_id    TEXT NOT NULL REFERENCES photos(file_id),
    number     TEXT NOT NULL,
    confidence REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS faces (
    file_id   TEXT NOT NULL REFERENCES photos(file_id),
    det_score REAL NOT NULL,
    size      INTEGER NOT NULL,     -- yüzün kısa kenarı, küçükse arka planda
    embedding BLOB NOT NULL         -- 512 tane float32, yani 2048 bayt
);
-- Taranan Drive linkleri. Önceden link saklanmıyordu, bir yarışı tekrar açmak ya da hangi
-- fotoğrafın hangi yarıştan geldiğini bilmek mümkün olmuyordu.
CREATE TABLE IF NOT EXISTS sources (
    folder_id  TEXT PRIMARY KEY,   -- Drive klasör ID'si, link bundan üretiliyor
    name       TEXT NOT NULL,      -- klasörün Drive'daki adı, genelde yarışın adı
    n_photos   INTEGER NOT NULL,   -- son listelendiğinde kaç fotoğraf vardı
    first_seen TEXT NOT NULL,
    last_seen  TEXT NOT NULL
);
-- Hangi fotoğraf hangi linkten geldi. Aynı fotoğraf iki linkte birden olabilir.
-- Fotoğraf henüz taranmamış olabilir, o yüzden photos tablosuna bağlı değil.
CREATE TABLE IF NOT EXISTS source_photos (
    folder_id TEXT NOT NULL REFERENCES sources(folder_id),
    file_id   TEXT NOT NULL,
    PRIMARY KEY (folder_id, file_id)
);
CREATE INDEX IF NOT EXISTS idx_source_photos_file ON source_photos(file_id);
CREATE INDEX IF NOT EXISTS idx_bibs_file ON bibs(file_id);
CREATE INDEX IF NOT EXISTS idx_faces_file ON faces(file_id);
"""


def connect(path: Path | str = config.INDEX_DB, timeout: float = 5.0) -> sqlite3.Connection:
    """Veritabanına bağlanır.

    isolation_level=None ile autocommit modunda açıyoruz. Python'un sqlite3 modülü normalde her
    yazmadan önce sessizce transaction açıp commit edilene kadar kilidi tutuyor. Streamlit her
    yenilemede yeni bağlantı açıyor ve eskisi açık kalıyor, eski bağlantıda unutulan transaction
    da yeni yazmaları kilitliyordu ("database is locked"). O yüzden transaction'ı artık sadece
    save_photo'da kendimiz açıyoruz. WAL modunda da okuyan ve yazan birbirini beklemiyor.
    """
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=timeout, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    _migrate(conn)
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Eski veritabanlarına yeni sütunları ekler.

    Adımları ayrı takip etmeye başlamadan önce taranan fotoğraflar hem OCR'dan hem yüz
    analizinden geçmişti, o yüzden eski satırlar "ikisi de yapıldı" (1) sayılıyor.
    """
    columns = {row[1] for row in conn.execute("PRAGMA table_info(photos)")}
    for column in ("ocr_done", "faces_done"):
        if column not in columns:
            conn.execute(f"ALTER TABLE photos ADD COLUMN {column} INTEGER NOT NULL DEFAULT 1")


def _set_scope(conn: sqlite3.Connection, file_ids: Iterable[str]) -> None:
    """Sorguları seçili fotoğraflarla sınırlamak için geçici bir tablo doldurur.

    `WHERE file_id IN (?, ?, ...)` 20 bin değerle çalışmıyor, SQLite'ın parametre sınırına takılıyor.
    Geçici tablo ve JOIN ile sınır yok, indeks sayesinde de hızlı. TEMP tablo diske yazılmıyor.
    """
    conn.execute("CREATE TEMP TABLE IF NOT EXISTS scope (file_id TEXT PRIMARY KEY)")
    conn.execute("DELETE FROM scope")
    conn.executemany("INSERT OR IGNORE INTO scope VALUES (?)", ((fid,) for fid in file_ids))


def scan_status(conn: sqlite3.Connection, file_ids: Iterable[str]) -> dict[str, tuple[bool, bool]]:
    """Daha önce görülen fotoğraflar için {file_id: (ocr_done, faces_done)}. Hiç görülmeyenler listede yok."""
    _set_scope(conn, file_ids)
    rows = conn.execute("SELECT file_id, ocr_done, faces_done FROM photos JOIN scope USING (file_id)")
    return {fid: (bool(ocr), bool(fc)) for fid, ocr, fc in rows}


def processed_ids(conn: sqlite3.Connection, file_ids: Iterable[str], with_ocr: bool = True) -> set[str]:
    """Verilen fotoğraflardan hangilerinin bu mod için taraması bitmiş?

    Yarış modunda (with_ocr=True) hem numara hem yüz gerekiyor, normal modda sadece yüz.
    """
    return {fid for fid, (ocr, fc) in scan_status(conn, file_ids).items() if fc and (ocr or not with_ocr)}


def save_photo(conn: sqlite3.Connection, file: DriveFile, bibs: list[BibReading] | None,
               faces: list[Face] | None) -> None:
    """Bir fotoğrafın sonuçlarını tek transaction'da yazar, yani ya hepsi yazılır ya hiçbiri.

    `None` gelirse o adım bu sefer çalışmamış demek, varsa eski sonuç kalıyor. Mesela normal
    modda taranmış bir fotoğraf yarış modunda açılınca sadece OCR çalışıyor, yüzler baştan
    hesaplanmıyor. Tarama yarıda kesilirse yarım kayıt kalmıyor, fotoğraf sonra yeniden işleniyor.
    """
    conn.execute("BEGIN IMMEDIATE")  # yazma kilidini en başta alıyoruz
    try:
        conn.execute(
            """INSERT INTO photos (file_id, name, folder) VALUES (?, ?, ?)
               ON CONFLICT (file_id) DO UPDATE SET name = excluded.name, folder = excluded.folder""",
            (file.id, file.name, file.folder),
        )
        if bibs is not None:
            conn.execute("DELETE FROM bibs WHERE file_id = ?", (file.id,))
            conn.executemany("INSERT INTO bibs VALUES (?, ?, ?)",
                             [(file.id, b.number, b.confidence) for b in bibs])
            conn.execute("UPDATE photos SET ocr_done = 1 WHERE file_id = ?", (file.id,))
        if faces is not None:
            conn.execute("DELETE FROM faces WHERE file_id = ?", (file.id,))
            conn.executemany("INSERT INTO faces VALUES (?, ?, ?, ?)",
                             [(file.id, f.det_score, f.size, f.embedding.astype(np.float32).tobytes())
                              for f in faces])
            conn.execute("UPDATE photos SET faces_done = 1 WHERE file_id = ?", (file.id,))
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise


def photos_with_bib(conn: sqlite3.Connection, file_ids: Iterable[str], number: str,
                    min_confidence: float) -> set[str]:
    _set_scope(conn, file_ids)
    rows = conn.execute(
        """SELECT DISTINCT file_id FROM bibs JOIN scope USING (file_id)
           WHERE number = ? AND confidence >= ?""",
        (number, min_confidence),
    )
    return {fid for (fid,) in rows}


def load_faces(conn: sqlite3.Connection, file_ids: Iterable[str],
               min_size: int = 0) -> tuple[list[str], list[int], np.ndarray]:
    """Seçili fotoğraflardaki yüzleri tek matris olarak döndürür: (file_id'ler, boyutlar, (N, 512))."""
    _set_scope(conn, file_ids)
    rows = conn.execute(
        "SELECT file_id, size, embedding FROM faces JOIN scope USING (file_id) WHERE size >= ?", (min_size,)
    ).fetchall()
    if not rows:
        return [], [], np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    ids = [fid for fid, _, _ in rows]
    sizes = [size for _, size, _ in rows]
    embeddings = np.stack([np.frombuffer(blob, dtype=np.float32) for _, _, blob in rows])
    return ids, sizes, embeddings


def all_photos(conn: sqlite3.Connection) -> list[DriveFile]:
    """İndeksteki bütün fotoğraflar. CLI'da link vermeden arama ve istatistik için.

    Drive ID'si yeterli: önizleme, indirme ve "Drive'da aç" linki ID'den üretiliyor.
    """
    rows = conn.execute("SELECT file_id, name, folder FROM photos ORDER BY folder, name")
    return [DriveFile(fid, name, folder) for fid, name, folder in rows]


def load_bibs(conn: sqlite3.Connection, file_ids: Iterable[str]) -> list[tuple[str, str, float]]:
    """Seçili fotoğraflardaki bütün numara okumaları, eşiksiz: [(file_id, numara, güven), ...]."""
    _set_scope(conn, file_ids)
    return conn.execute("SELECT file_id, number, confidence FROM bibs JOIN scope USING (file_id)").fetchall()


@dataclass(frozen=True)
class Source:
    folder_id: str
    name: str
    n_photos: int    # son listelendiğinde Drive'da kaç fotoğraf vardı
    n_scanned: int   # bunlardan kaçının yüz analizi yapılmış
    first_seen: str
    last_seen: str

    @property
    def link(self) -> str:
        return f"https://drive.google.com/drive/folders/{self.folder_id}"


def save_source(conn: sqlite3.Connection, folder_id: str, name: str, files: Iterable[DriveFile]) -> None:
    """Listelenen bir Drive linkini ve içindeki fotoğrafları kaydeder.

    Link listelendiği anda çağrılıyor, taramayı beklemiyor. Kullanıcı linki yapıştırdığı an kaydedilmiş oluyor.
    Fotoğraf listesi her seferinde baştan yazılıyor, Drive'dan silinen ya da eklenen fotoğraflar da güncel kalsın.
    """
    now = datetime.now().isoformat(timespec="seconds")
    file_ids = list(dict.fromkeys(f.id for f in files))
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute(
            """INSERT INTO sources (folder_id, name, n_photos, first_seen, last_seen) VALUES (?, ?, ?, ?, ?)
               ON CONFLICT (folder_id) DO UPDATE SET name = excluded.name, n_photos = excluded.n_photos,
                                                     last_seen = excluded.last_seen""",
            (folder_id, name, len(file_ids), now, now),
        )
        conn.execute("DELETE FROM source_photos WHERE folder_id = ?", (folder_id,))
        conn.executemany("INSERT INTO source_photos VALUES (?, ?)", ((folder_id, fid) for fid in file_ids))
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise


def list_sources(conn: sqlite3.Connection) -> list[Source]:
    """Kayıtlı linkler, en son kullanılan en üstte."""
    rows = conn.execute(
        """SELECT s.folder_id, s.name, s.n_photos, COUNT(p.file_id), s.first_seen, s.last_seen
           FROM sources s
           LEFT JOIN source_photos sp USING (folder_id)
           LEFT JOIN photos p ON p.file_id = sp.file_id AND p.faces_done = 1
           GROUP BY s.folder_id ORDER BY s.last_seen DESC"""
    )
    return [Source(*row) for row in rows]


def source_file_ids(conn: sqlite3.Connection, folder_ids: Iterable[str]) -> set[str]:
    """Verilen linklerdeki bütün fotoğrafların ID'leri."""
    folder_ids = list(folder_ids)
    if not folder_ids:
        return set()
    placeholders = ",".join("?" * len(folder_ids))  # link sayısı az, parametre sınırına takılmaz
    rows = conn.execute(f"SELECT DISTINCT file_id FROM source_photos WHERE folder_id IN ({placeholders})", folder_ids)
    return {fid for (fid,) in rows}
