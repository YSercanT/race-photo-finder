"""Fotoğrafları listeleme ve doğru yönde okuma."""

import sys
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
from PIL import Image, ImageOps

from photo_finder import config


def list_images(folder: Path) -> list[Path]:
    """Klasördeki tüm fotoğrafları, alt klasörler dahil, sıralı döndürür."""
    return sorted(
        p for p in Path(folder).rglob("*")
        if p.is_file() and p.suffix.lower() in config.IMAGE_EXTENSIONS
    )


def load_image(source: Path | BinaryIO, max_side: int = config.MAX_IMAGE_SIDE) -> np.ndarray:
    """Resmi okuyup BGR numpy dizisi olarak döndürür, OpenCV ve InsightFace bu formatı istiyor.

    `source` bir dosya yolu da olabilir, bellekteki bir dosya da (yüklenen selfie, Drive'dan inen fotoğraf).
    """
    with Image.open(source) as img:
        img = ImageOps.exif_transpose(img)    # kamera dikey çekimi yan kaydedip EXIF'e not düşüyor, onu uyguluyoruz
        img = img.convert("RGB")              # PNG'deki şeffaflık, siyah beyaz vs. hepsi 3 kanala
        img.thumbnail((max_side, max_side))   # oranı bozmadan küçültür, küçük resmi büyütmez
        rgb = np.asarray(img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


if __name__ == "__main__":
    # Hızlı deneme için: python -m photo_finder.images data/races/<yarış>
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else config.RACES_DIR
    paths = list_images(folder)
    print(f"{len(paths)} fotoğraf bulundu: {folder}")
    for path in paths[:5]:
        print(f"  {path.name}: {load_image(path).shape}")
