"""Ana sayfa ve etiketleme sayfasının ortak kullandığı Streamlit yardımcıları.

app.py bir script, import edilince bütün sayfa çalışıyor. Ortak parçalar o yüzden burada.
Cache'ler bu modülde tanımlı olduğu için iki sayfa aynı cache'i paylaşıyor: bir sayfada listelenen
Drive klasörü öbüründe tekrar listelenmiyor.
"""

import os
from io import BytesIO

import numpy as np
import streamlit as st

from photo_finder import config, database, download, faces
from photo_finder.images import load_image


def get_api_key() -> str:
    """Anahtarı önce ortam değişkeninde, sonra secrets.toml'da arar; ikisinde de yoksa kullanıcıya sorar."""
    key = os.environ.get(config.GOOGLE_API_KEY_ENV)
    if not key:
        try:
            key = st.secrets.get(config.GOOGLE_API_KEY_ENV)
        except Exception:  # noqa: BLE001 - secrets.toml yoksa Streamlit hata veriyor
            key = None
    return key or st.sidebar.text_input("Google API anahtarı", type="password")


@st.cache_data(ttl=3600, show_spinner="Drive klasörü listeleniyor...")
def list_folder(folder_id: str, api_key: str, with_prefix: bool) -> list[download.DriveFile]:
    name = download.get_folder_name(folder_id, api_key)
    # Birden fazla link girildiyse klasörler linkin adıyla gruplansın
    files = download.list_drive_images(folder_id, api_key, prefix=name if with_prefix else "")
    # Linki burada kaydediyoruz. Fonksiyon cache'li olduğu için her tıklamada değil, link ilk listelendiğinde
    # (ya da cache süresi dolunca) bir kez çalışıyor.
    database.save_source(database.connect(), folder_id, name, files)
    return files


@st.cache_data(max_entries=20, show_spinner="Yüz analiz ediliyor...")
def reference_from_selfies(selfie_bytes: tuple[bytes, ...]) -> tuple[np.ndarray, int]:
    # Cache sadece bellekte duruyor, diske bir şey yazılmıyor. Aynı fotoğraflar tekrar gelirse model yeniden çalışmaz.
    return faces.build_reference([load_image(BytesIO(b)) for b in selfie_bytes])


@st.cache_data(max_entries=300, show_spinner=False)
def preview(file: download.DriveFile, api_key: str) -> np.ndarray:
    return load_image(BytesIO(download.fetch_image_bytes(file, api_key, max_side=800)), max_side=800)
