"""Değerlendirme için etiketler: hangi fotoğrafta ben varım, hangisinde yokum.

Her yarışın kendi dosyası var (data/labels/<yarış>.csv), çünkü numara yarışa özgü ve dev/test ayrımı
yarışa göre yapılıyor. Sütunlar:

    file_id  Drive dosya ID'si. Dosya adı yetmiyor, farklı fotoğrafçıların klasörlerinde aynı ad olabiliyor
    folder   okurken işe yarasın diye, hesaplarda kullanılmıyor
    name     aynı sebeple
    is_me    1 ya da 0
    pool     "aday": gevşek aramanın bulduğu fotoğraf, "rastgele": havuz dışından rastgele seçilen
"""

import csv
import os
import random
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

from photo_finder import config
from photo_finder.folders import normalize

FIELDS = ["file_id", "folder", "name", "is_me", "pool"]
CANDIDATE, RANDOM = "aday", "rastgele"


def label_path(race_name: str, labels_dir: Path = config.LABELS_DIR) -> Path:
    """'Efes Ultra 2026 - FOTOĞRAFLAR' için data/labels/efes_ultra_2026_fotograflar.csv"""
    slug = re.sub(r"[^a-z0-9]+", "_", normalize(race_name)).strip("_") or "yaris"
    return labels_dir / f"{slug}.csv"


def load_labels(path: Path) -> dict[str, dict]:
    """{file_id: satır}. Dosya yoksa boş döner, ilk kez etiketleniyor demek."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {row["file_id"]: row for row in csv.DictReader(f)}


def save_labels(path: Path, rows: dict[str, dict]) -> None:
    """Etiketlerin hepsini yazar. Önce geçici dosyaya yazıp sonra yerine koyuyoruz: yazarken program
    kapanırsa yarım bir CSV kalmasın, eski dosya sağlam dursun."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for file_id in sorted(rows):
            writer.writerow(rows[file_id])
    os.replace(tmp, path)


def build_pool(candidates: Iterable[str], all_ids: Sequence[str], n_random: int = config.EVAL_RANDOM_SAMPLE,
               seed: str = "") -> list[tuple[str, str]]:
    """Etiketlenecek fotoğraflar: [(file_id, havuz), ...], karışık sırada.

    Adaylar gevşek aramadan geliyor. Rastgele örnek havuz dışından: orada da bana ait fotoğraf çıkarsa
    aday araması bir şey kaçırıyor demek. Sıra karışık, yoksa önce adaylar gelir ve "baştakiler benim" diye
    bir beklenti oluşur. `seed` yarışın adı; aynı yarış her açıldığında aynı örnek ve aynı sıra gelsin.
    """
    candidates = list(dict.fromkeys(candidates))
    taken = set(candidates)
    rest = sorted(fid for fid in all_ids if fid not in taken)  # sıralıyoruz ki örnek veritabanı sırasına bağlı olmasın
    rng = random.Random(seed)
    sample = rng.sample(rest, min(n_random, len(rest)))
    pool = [(fid, CANDIDATE) for fid in candidates] + [(fid, RANDOM) for fid in sample]
    rng.shuffle(pool)
    return pool
