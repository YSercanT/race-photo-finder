"""Google Drive klasörlerini listeleme ve fotoğrafları belleğe indirme.

Diske hiçbir şey yazılmıyor. Fotoğraf belleğe geliyor, işleniyor ve atılıyor.
"""

import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import requests

from photo_finder import config

API_URL = "https://www.googleapis.com/drive/v3/files"
FOLDER_MIME = "application/vnd.google-apps.folder"
LIST_WORKERS = 8  # aynı anda kaç klasör listelenecek

_local = threading.local()


def thread_session() -> requests.Session:
    """Her thread'e ayrı bir Session. requests.Session'ı thread'ler arasında paylaşmak güvenli değil."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    return _local.session


class DriveError(RuntimeError):
    """Kullanıcıya olduğu gibi gösterilebilecek Drive hataları."""


@dataclass(frozen=True)
class DriveFile:
    id: str
    name: str
    folder: str                         # ana klasöre göre yolu, örneğin "CP1/Ahmet". Ana klasördeyse boş
    thumbnail_link: str | None = None   # Drive'ın hazırladığı küçük sürümün linki, kısa süre geçerli

    @property
    def view_url(self) -> str:
        return f"https://drive.google.com/file/d/{self.id}/view"


def parse_folder_id(link: str) -> str:
    """Linkten klasör ID'sini çıkarır: '.../drive/folders/<ID>?usp=sharing' için '<ID>'."""
    link = link.strip()
    for pattern in (r"/folders/([\w-]+)", r"[?&]id=([\w-]+)"):
        if match := re.search(pattern, link):
            return match.group(1)
    if re.fullmatch(r"[\w-]{10,}", link):  # link yerine direkt ID yapıştırılmış olabilir
        return link
    raise DriveError("Bu geçerli bir Google Drive klasör linki değil.")


def _get(session: requests.Session, url: str, params: dict) -> requests.Response:
    response = session.get(url, params=params, timeout=60)
    if response.status_code in (403, 404):
        raise DriveError(
            "Drive erişimi reddedildi. Klasörün “Bağlantıya sahip olan herkes” ayarıyla paylaşılmış olduğunu, "
            "API anahtarının doğru ve Drive API'nin etkin olduğunu kontrol et."
        )
    response.raise_for_status()
    return response


def _list_children(session: requests.Session, folder_id: str, api_key: str):
    """Bir klasörün içindekileri döndürür. Drive sonuçları 1000'erli sayfalar halinde veriyor."""
    params = {
        "q": f"'{folder_id}' in parents and trashed = false",
        "fields": "nextPageToken, files(id, name, mimeType, thumbnailLink)",
        "pageSize": 1000,
        "key": api_key,
        "supportsAllDrives": "true",
        "includeItemsFromAllDrives": "true",
    }
    while True:
        data = _get(session, API_URL, params).json()
        yield from data.get("files", [])
        if "nextPageToken" not in data:
            return
        params["pageToken"] = data["nextPageToken"]


def get_folder_name(folder_id: str, api_key: str, session: requests.Session | None = None) -> str:
    session = session or requests.Session()
    params = {"fields": "name", "key": api_key, "supportsAllDrives": "true"}
    return _get(session, f"{API_URL}/{folder_id}", params).json()["name"]


def list_drive_images(folder_id: str, api_key: str, session: requests.Session | None = None,
                      prefix: str = "") -> list[DriveFile]:
    """Klasör ağacını gezip tüm fotoğrafları, hangi alt klasörde olduklarıyla birlikte döndürür.

    Ağacı seviye seviye geziyoruz ve aynı seviyedeki klasörleri paralel listeliyoruz. Her istek ağı
    beklediği için 79 klasörü tek tek sormak bir dakika sürüyordu, böyle 12 saniyeye indi.
    `prefix`: birden fazla link varsa yollar linkin adıyla başlasın diye.
    `session`: testlerde sahte oturum vermek için. Verilmezse her thread kendi oturumunu açıyor.
    """
    def children(folder: tuple[str, str]) -> tuple[str, list[dict]]:
        folder_id_, path = folder
        return path, list(_list_children(session or thread_session(), folder_id_, api_key))

    images = []
    level = [(folder_id, prefix)]  # (klasör ID, yol)
    with ThreadPoolExecutor(max_workers=LIST_WORKERS) as pool:
        while level:
            next_level = []
            for path, items in pool.map(children, level):
                for item in items:
                    if item["mimeType"] == FOLDER_MIME:
                        next_level.append((item["id"], f"{path}/{item['name']}".lstrip("/")))
                    elif item["mimeType"].startswith("image/"):
                        images.append(DriveFile(item["id"], item["name"], path, item.get("thumbnailLink")))
            level = next_level
    return sorted(images, key=lambda f: (f.folder, f.name))


def fetch_image_bytes(file: DriveFile, api_key: str, session: requests.Session | None = None,
                      max_side: int = config.MAX_IMAGE_SIDE) -> bytes:
    """Fotoğrafı belleğe indirir.

    Önce Drive'ın küçültülmüş sürümünü deniyor (yaklaşık 0.5 MB). Modeller zaten en fazla
    `max_side` piksel görüyor, birkaç MB'lık orijinali indirmenin anlamı yok. Küçük sürüm
    gelmezse orijinali indiriyor.
    """
    session = session or requests.Session()
    if file.thumbnail_link:
        # Link "...=s220" diye bitiyor, sondaki boyutu değiştirince daha büyük sürümü veriyor
        url = re.sub(r"=s\d+$", f"=s{max_side}", file.thumbnail_link)
        try:
            response = session.get(url, timeout=60)
            if response.ok and response.headers.get("content-type", "").startswith("image/"):
                return response.content
        except requests.RequestException:
            pass
    params = {"alt": "media", "key": api_key, "supportsAllDrives": "true"}
    return _get(session, f"{API_URL}/{file.id}", params).content
