"""Klasör seçimi için yardımcılar: gruplama ve Türkçe karakterden etkilenmeyen kelime arama."""

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable

ROOT_LABEL = "(ana klasör)"


def normalize(text: str) -> str:
    """'ÖDÜL TÖRENİ' yazısını 'odul toreni', 'Çocuk Koşusu' yazısını 'cocuk kosusu' yapar.

    Kullanıcı Türkçe karakterli de yazabilir, karaktersiz de, ikisi de bulunmalı.
    Python'un lower() fonksiyonu Türkçe I ve İ'yi doğru çevirmiyor, o yüzden önce bunları elle düzeltiyoruz.
    """
    text = text.replace("İ", "i").replace("I", "i").replace("ı", "i").lower()
    decomposed = unicodedata.normalize("NFKD", text)  # 'ö' harfini 'o' ve noktalarına ayırır, noktaları sonra atıyoruz
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def parse_keywords(text: str) -> list[str]:
    """'21k, Finish ,  ' gibi bir girdiyi ['21k', 'finish'] listesine çevirir."""
    return [k for k in (normalize(part.strip()) for part in text.split(",")) if k]


def _compact(text: str) -> str:
    """Harf ve rakam dışındaki her şeyi atar, böylece '21 K' ve '21-K' de '21k' oluyor."""
    return re.sub(r"[^a-z0-9]", "", text)


def matches_any(folder: str, keywords: list[str]) -> bool:
    """Klasör yolunda (üst klasörler dahil) aranan kelimelerden biri geçiyor mu?"""
    path = _compact(normalize(folder))
    return any(_compact(k) in path for k in keywords if _compact(k))


def group_folders(folders: Iterable[str]) -> dict[str, list[str]]:
    """Klasör yollarını en üstteki klasöre göre gruplar, örneğin {'BURAK': ['BURAK/SATURDAY/1-START', ...]}."""
    groups: dict[str, list[str]] = {}
    for folder in sorted(set(folders)):
        top = folder.split("/", 1)[0] or ROOT_LABEL
        groups.setdefault(top, []).append(folder)
    return groups


def label(folder: str, top: str, counts: Counter) -> str:
    """Grup içindeki klasörün etiketi. Üst klasörün adı zaten grup başlığında yazdığı için tekrar edilmiyor."""
    rest = folder[len(top) + 1:] if folder.startswith(top + "/") else ""
    return f"{rest or '(doğrudan bu klasör)'} ({counts[folder]} fotoğraf)"
