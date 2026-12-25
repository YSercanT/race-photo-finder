"""İndeks ve arama skorları hakkında istatistikler. CLI'daki `stats` komutu kullanıyor.

Buradaki fonksiyonlar model ya da veritabanı çalıştırmıyor, hazır sayılarla hesap yapıyor.
"""

from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np


def histogram(values: Iterable[float], edges: Sequence[float]) -> list[tuple[str, int]]:
    """Değerleri aralıklara dağıtır: [("0.30-0.40", 12), ...]. Son aralık "0.80+" gibi üstü açık."""
    values = np.asarray(list(values), dtype=float)
    rows = []
    for low, high in zip(edges, list(edges[1:]) + [None]):
        mask = values >= low if high is None else (values >= low) & (values < high)
        label = f"{low:g}+" if high is None else f"{low:g}-{high:g}"
        rows.append((label, int(mask.sum())))
    return rows


def bar_chart(rows: list[tuple[str, int]], width: int = 40) -> str:
    """Terminal için basit yatay çubuk grafik."""
    peak = max((n for _, n in rows), default=0) or 1
    label_width = max((len(label) for label, _ in rows), default=0)
    return "\n".join(f"  {label:>{label_width}}  {'█' * round(width * n / peak):<{width}} {n}"
                     for label, n in rows)


def per_photo_counts(file_ids: Iterable[str], all_ids: Iterable[str]) -> Counter:
    """Fotoğraf başına kaç kayıt var? Hiç kaydı olmayan fotoğraflar 0 olarak sayılıyor."""
    counts = Counter(file_ids)
    return Counter({fid: counts.get(fid, 0) for fid in all_ids})


def top_bibs(readings: Iterable[tuple[str, str, float]], min_confidence: float, n: int = 10) -> list[tuple[str, int]]:
    """En çok fotoğrafta görülen numaralar. Bir numara aynı fotoğrafta iki kez okunsa da bir sayılıyor.

    Listenin başındakiler genelde koşucu değil afiş ya da sponsor yazısı, search.is_banner bunları ayırıyor.
    """
    photos = {(fid, number) for fid, number, conf in readings if conf >= min_confidence}
    return Counter(number for _, number in photos).most_common(n)


def score_summary(best_scores: Sequence[float], threshold: float) -> dict[str, float]:
    """Bir selfie'nin fotoğraf başına en iyi skorlarının özeti.

    Bunlar olasılık değil, iki yüz vektörünün benzerliği (cosine). Önemli olan dağılımın şekli: sen olan
    fotoğraflar sağda küçük bir tepe oluşturur, yabancılar solda büyük bir yığın. İkisinin arası boşsa
    eşik kolay seçilir; iç içe geçiyorsa hangi eşiği seçersen seç ya kaçırır ya yanlış getirirsin.
    """
    scores = np.asarray(best_scores, dtype=float)
    if scores.size == 0:
        return {"photos": 0, "above": 0, "max": 0.0, "median": 0.0, "p99": 0.0}
    return {
        "photos": int(scores.size),
        "above": int((scores >= threshold).sum()),
        "max": float(scores.max()),
        "median": float(np.median(scores)),
        "p99": float(np.percentile(scores, 99)),
    }
