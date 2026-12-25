"""Taranmış fotoğraflarda numara ve yüz araması. Model çalıştırmadığı için hızlı."""

import re
import sqlite3
from collections.abc import Collection
from dataclasses import dataclass

import numpy as np

from photo_finder import config, database
from photo_finder.faces import average_embedding, cosine_similarity


@dataclass(frozen=True)
class Match:
    file_id: str
    bib_match: bool
    face_score: float | None = None  # fotoğraftaki en benzer yüzün skoru, yüzle aranmadıysa None
    face_size: int | None = None     # o yüzün boyutu, küçükse arka planda yakalanmışsın demek


def best_faces(file_ids: list[str], sizes: list[int], scores: np.ndarray) -> dict[str, tuple[float, int]]:
    """Yüz başına skorları fotoğraf başına indirir. Fotoğrafta 5 yüz varsa en benzeri kalır.

    Fotoğrafın odağında kimin olduğu önemli değil, en benzer yüz arka plandaki de olabilir.
    """
    best: dict[str, tuple[float, int]] = {}
    for file_id, size, score in zip(file_ids, sizes, scores):
        if file_id not in best or score > best[file_id][0]:
            best[file_id] = (float(score), size)
    return best


def is_banner(n_with_number: int, n_photos: int) -> bool:
    """Bu kadar fotoğrafta görünen bir numara bir koşucuya ait olabilir mi? Kural için config'e bak."""
    return (n_with_number >= config.BANNER_MIN_PHOTOS
            and n_photos > 0 and n_with_number / n_photos >= config.BANNER_MIN_SHARE)


def _photos_with_number(conn: sqlite3.Connection, file_ids: Collection[str], bib: str | None,
                        min_confidence: float) -> set[str]:
    """Numarası okunan fotoğraflar, afiş kontrolü yapmadan. "#12 34" yazılsa da sadece rakamlara bakılıyor."""
    if bib and (number := re.sub(r"\D", "", bib)):
        return database.photos_with_bib(conn, file_ids, number, min_confidence)
    return set()


def banner_share(conn: sqlite3.Connection, file_ids: Collection[str], bib: str | None,
                 min_confidence: float = config.OCR_MIN_CONFIDENCE) -> float | None:
    """Numara afişse seçili fotoğrafların yüzde kaçında göründüğünü, değilse None döndürür.

    Arayüz ve CLI kullanıcıyı uyarmak için kullanıyor. Arama afiş numarasını zaten kendisi yok sayıyor.
    """
    found = _photos_with_number(conn, file_ids, bib, min_confidence)
    return len(found) / len(file_ids) if is_banner(len(found), len(file_ids)) else None


def _bib_ids(conn: sqlite3.Connection, file_ids: Collection[str], bib: str | None,
             min_confidence: float) -> set[str]:
    """Numara eşleşmesi sayılacak fotoğraflar.

    Numara afişse boş döner. Yoksa her fotoğrafa "numara tuttu" yazılır, kişinin gerçek fotoğrafları
    yüzlerce afişli karenin arasında kaybolur. Query expansion da afişli kareleri kesin sanıp referansı bozar.
    """
    found = _photos_with_number(conn, file_ids, bib, min_confidence)
    return set() if is_banner(len(found), len(file_ids)) else found


def search(conn: sqlite3.Connection, file_ids: Collection[str], bib: str | None = None,
           reference: np.ndarray | None = None,
           face_threshold: float = config.FACE_SIMILARITY_THRESHOLD,
           ocr_min_confidence: float = config.OCR_MIN_CONFIDENCE,
           min_face_size: int = config.FACE_MIN_SIZE) -> list[Match]:
    """Seçili fotoğraflar arasında numarası ya da yüzü eşleşenleri bulur.

    Önce hem numarası hem yüzü tutanlar gelir, sonra numarayla bulunanlar, en son yüz skoruna göre diğerleri.
    """
    bib_ids = _bib_ids(conn, file_ids, bib, ocr_min_confidence)

    faces: dict[str, tuple[float, int]] = {}
    if reference is not None:
        ids, sizes, embeddings = database.load_faces(conn, file_ids, min_size=min_face_size)
        faces = best_faces(ids, sizes, cosine_similarity(reference, embeddings))

    face_ids = {fid for fid, (score, _) in faces.items() if score >= face_threshold}
    matches = [
        Match(fid, fid in bib_ids, *faces.get(fid, (None, None)))
        for fid in bib_ids | face_ids
    ]
    return sorted(matches, key=lambda m: (
        not (m.bib_match and (m.face_score or 0) >= face_threshold),
        not m.bib_match,
        -(m.face_score or 0),
    ))


def expansion_seeds(file_ids: list[str], sizes: list[int], scores: np.ndarray, bib_ids: Collection[str],
                    face_threshold: float = config.FACE_SIMILARITY_THRESHOLD,
                    seed_score: float = config.EXPANSION_SEED_SCORE,
                    max_seeds: int = config.EXPANSION_MAX_SEEDS) -> list[int]:
    """Referansa katılacak yüzlerin sırası (embedding matrisindeki satır numaraları).

    Her fotoğraftan sadece en benzer yüz aday oluyor, o da küçük değilse. Arka plandaki 25 piksellik bir
    yüzün vektörü bulanık, referansı bozabilir. Aday ya numarayla doğrulanmış olmalı ya da skoru tek başına
    çok yüksek olmalı. En yüksek skorlu `max_seeds` tanesi seçiliyor.
    """
    best: dict[str, int] = {}
    for i, (fid, size) in enumerate(zip(file_ids, sizes)):
        if size >= config.FACE_MIN_SIZE and (fid not in best or scores[i] > scores[best[fid]]):
            best[fid] = i
    seeds = [i for fid, i in best.items()
             if scores[i] >= seed_score or (fid in bib_ids and scores[i] >= face_threshold)]
    return sorted(seeds, key=lambda i: -scores[i])[:max_seeds]


def expand_reference(conn: sqlite3.Connection, file_ids: Collection[str], reference: np.ndarray,
                     bib: str | None = None,
                     face_threshold: float = config.FACE_SIMILARITY_THRESHOLD,
                     ocr_min_confidence: float = config.OCR_MIN_CONFIDENCE,
                     selfie_weight: float = config.EXPANSION_SELFIE_WEIGHT) -> tuple[np.ndarray, int]:
    """Kesin bulunan fotoğraflardaki yüzlerle referansı güçlendirir (query expansion).

    Selfie'nin ışığı ve açısı yarış fotoğraflarından farklı, o yüzden skorlar düşük kalıyor. Bu yarıştan
    kesin bulduğumuz fotoğraflar ise diğer yarış fotoğraflarına çok daha benziyor. Onların yüzlerinin
    ortalamasını selfie'yle karıştırıp aramayı yeni referansla tekrarlıyoruz.

    (yeni referans, kullanılan fotoğraf sayısı) döner. Uygun fotoğraf yoksa referans olduğu gibi kalır.
    """
    bib_ids = _bib_ids(conn, file_ids, bib, ocr_min_confidence)
    ids, sizes, embeddings = database.load_faces(conn, file_ids, min_size=config.FACE_MIN_SIZE)
    seeds = expansion_seeds(ids, sizes, cosine_similarity(reference, embeddings), bib_ids, face_threshold)
    if not seeds:
        return reference, 0
    from_event = average_embedding(list(embeddings[seeds]))
    # İki birim vektörün ağırlıklı ortalaması da tekrar normalize edilmeli, average_embedding ile aynı sebep
    mixed = selfie_weight * reference + (1 - selfie_weight) * from_event
    return (mixed / np.linalg.norm(mixed)).astype(np.float32), len(seeds)


def together(results: dict[str, list[Match]]) -> list[str]:
    """Aranan herkesin birlikte göründüğü fotoğrafları döndürür.

    Sıralama ilk kişinin sonuçlarına göre, böylece en emin eşleşmeler yine üstte kalıyor.
    Tek kişi aranıyorsa "birlikte" diye bir şey yok, boş liste döner.
    """
    if len(results) < 2:
        return []
    common = set.intersection(*({m.file_id for m in matches} for matches in results.values()))
    first = next(iter(results.values()))
    return [m.file_id for m in first if m.file_id in common]
