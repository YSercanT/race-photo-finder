"""Drive'daki fotoğrafları tarayıp sonuçları veritabanına yazma. Yavaş kısım burası, her fotoğraf için bir kez çalışıyor."""

import sqlite3
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from itertools import islice

from photo_finder import config, database
from photo_finder.bibs import get_reader, read_bibs
from photo_finder.download import DriveFile, fetch_image_bytes, thread_session
from photo_finder.faces import detect_faces, get_app
from photo_finder.images import load_image


@dataclass(frozen=True)
class ScanProgress:
    done: int
    total: int
    file: DriveFile
    error: str | None = None


def prefetch(items: Iterable, fn: Callable, workers: int) -> Iterator[tuple]:
    """`fn(item)`'ı arka planda paralel çalıştırıp sonuçları sırayla (item, sonuç) olarak verir.

    İndirme ağı bekliyor, işleme ise GPU ve CPU'yu kullanıyor. Biri öbürünü beklemesin diye
    sıradaki fotoğraflar arka planda iniyor. Önden en fazla `workers * 2` fotoğraf indiriliyor,
    yoksa işlemeden hızlı inip belleği doldururlar. Hata olursa sonuç yerine Exception dönüyor,
    tek bir bozuk dosya bütün taramayı durdurmuyor.
    """
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        window = deque((item, pool.submit(fn, item)) for item in islice(iterator, workers * 2))
        while window:
            item, future = window.popleft()
            if (next_item := next(iterator, None)) is not None:
                window.append((next_item, pool.submit(fn, next_item)))
            try:
                yield item, future.result()
            except Exception as exc:  # noqa: BLE001 - hatayı çağırana iletiyoruz
                yield item, exc


def plan_scan(files: list[DriveFile], status: dict[str, tuple[bool, bool]],
              with_ocr: bool) -> list[tuple[DriveFile, bool, bool]]:
    """Her fotoğraf için hangi adımların çalışacağını çıkarır: [(dosya, ocr_gerekli, yüz_gerekli), ...].

    Yapılmış adımı tekrar çalıştırmıyor. Normal modda taranmış bir fotoğraf yarış modunda
    açılınca sadece OCR çalışıyor. Bütün adımları tamam olan fotoğraf listeye hiç girmiyor.
    """
    plan = []
    for file in files:
        ocr_done, faces_done = status.get(file.id, (False, False))
        need_ocr = with_ocr and not ocr_done
        need_faces = not faces_done
        if need_ocr or need_faces:
            plan.append((file, need_ocr, need_faces))
    return plan


def index_drive_files(conn: sqlite3.Connection, files: list[DriveFile], api_key: str,
                      with_ocr: bool = True) -> Iterator[ScanProgress]:
    """Eksik adımı olan fotoğrafları indirir, OCR ve yüz analizinden geçirip veritabanına yazar.

    with_ocr=False normal fotoğraf modu demek. Numara okunmadığı için tarama epey hızlanıyor.
    """
    plan = plan_scan(files, database.scan_status(conn, (f.id for f in files)), with_ocr)
    steps = {file.id: (need_ocr, need_faces) for file, need_ocr, need_faces in plan}

    def fetch(file: DriveFile) -> bytes:
        return fetch_image_bytes(file, api_key, session=thread_session())

    todo = [file for file, _, _ in plan]
    for i, (file, data) in enumerate(prefetch(todo, fetch, config.DOWNLOAD_WORKERS), start=1):
        error = None
        try:
            if isinstance(data, Exception):
                raise data
            image = load_image(BytesIO(data))
            need_ocr, need_faces = steps[file.id]
            # Eşik 0 veriyoruz, tüm okumaları saklayıp elemeyi arama sırasında yapıyoruz
            database.save_photo(conn, file,
                                read_bibs(image, min_confidence=0.0) if need_ocr else None,
                                detect_faces(image) if need_faces else None)
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
        yield ScanProgress(i, len(todo), file, error)


def load_models(with_ocr: bool = True) -> None:
    """Modelleri önceden yükler. Bir kez yükleniyorlar, tekrar çağırmanın maliyeti yok. Normal modda OCR modeli gerekmiyor."""
    if with_ocr:
        get_reader()
    get_app()
