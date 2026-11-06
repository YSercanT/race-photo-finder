"""EasyOCR ile göğüs numarası okuma."""

import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from photo_finder import config


@dataclass(frozen=True)
class BibReading:
    number: str        # metin olarak tutuyoruz, "0042" ile "42" farklı numaralar olabilir
    confidence: float  # EasyOCR'ın ne kadar emin olduğu, 0-1 arası


@lru_cache(maxsize=1)
def get_reader():
    """EasyOCR modelini bir kez yükler, sonra hep aynısını kullanır.

    Model birkaç saniyede yükleniyor ve GPU'da yer kaplıyor, her fotoğrafta baştan yüklesek
    binlerce fotoğrafta saatler giderdi. Import'u da buraya koydum, çünkü easyocr PyTorch'u da
    getiriyor ve ağır. Sadece OCR gerçekten lazım olduğunda yüklensin.
    """
    import easyocr

    # CUDA yoksa EasyOCR uyarı verip kendisi CPU'ya geçiyor
    return easyocr.Reader(["en"], gpu=True, verbose=False)


def parse_bibs(
    raw_results: list[tuple],
    min_confidence: float = config.OCR_MIN_CONFIDENCE,
    min_digits: int = config.BIB_MIN_DIGITS,
    max_digits: int = config.BIB_MAX_DIGITS,
) -> list[BibReading]:
    """EasyOCR'ın ham çıktısını [(kutu, metin, güven), ...] numara listesine çevirir.

    Modele hiç dokunmuyor, o yüzden testleri model olmadan çalışabiliyor.
    """
    best: dict[str, float] = {}
    for _bbox, text, confidence in raw_results:
        if confidence < min_confidence:
            continue
        number = re.sub(r"\D", "", text)  # "12 34" gibi okumalar "1234" olsun
        if not (min_digits <= len(number) <= max_digits):
            continue
        # Aynı numara iki kez okunduysa daha emin olanı kalsın
        best[number] = max(confidence, best.get(number, 0.0))

    readings = [BibReading(number, conf) for number, conf in best.items()]
    return sorted(readings, key=lambda r: r.confidence, reverse=True)


def read_bibs(image: np.ndarray, min_confidence: float = config.OCR_MIN_CONFIDENCE) -> list[BibReading]:
    """Resimdeki göğüs numaralarını okur."""
    # Modele sadece rakam aramasını söylüyoruz, böylece O ile 0, I ile 1, S ile 5 karışmıyor
    raw = get_reader().readtext(image, allowlist="0123456789")
    return parse_bibs(raw, min_confidence=min_confidence)


if __name__ == "__main__":
    # Hızlı deneme için: python -m photo_finder.bibs data/races/<yarış>
    from photo_finder.images import list_images, load_image

    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else config.RACES_DIR
    for path in list_images(folder):
        readings = read_bibs(load_image(path))
        found = ", ".join(f"{r.number} ({r.confidence:.2f})" for r in readings) or "-"
        print(f"{path.name}: {found}")
