"""Klasör yolları, eşikler ve model ayarları. Hepsi burada toplu dursun diye."""

from pathlib import Path

# --- Yollar ---
# Bu dosya photo_finder/ içinde, proje kökü iki klasör yukarıda
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RACES_DIR = DATA_DIR / "races"
REFERENCE_DIR = DATA_DIR / "reference"
LABELS_DIR = DATA_DIR / "labels"
SPLITS_FILE = DATA_DIR / "splits.json"
INDEX_DIR = ROOT_DIR / "index"
INDEX_DB = INDEX_DIR / "photos.db"

# --- Google Drive ---
# Anahtarı koda yazmıyoruz, ortam değişkeninden ya da .streamlit/secrets.toml'dan okunuyor
GOOGLE_API_KEY_ENV = "GOOGLE_API_KEY"
DOWNLOAD_WORKERS = 8  # aynı anda kaç fotoğraf indirilecek

# Taramadan önce süre tahmini için kendi bilgisayarımda ölçtüğüm ortalamalar (RTX 5060, 32 çekirdek).
# Yarış modunda OCR ve yüz birlikte ~1.6 sn, normal modda sadece yüz ~0.6 sn sürüyor.
SCAN_SECONDS_PER_PHOTO = {"race": 1.6, "photos": 0.6}

# --- Görüntü ---
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

MAX_IMAGE_SIDE = 2048

# --- Modeller ---
FACE_MODEL = "buffalo_l"
# Yüz bulucu resme iki farklı boyutta bakıyor:
#   128 kameraya çok yakın, ekranı dolduran yüzler için (selfie, podyum)
#   1024 uzaktaki ve arka plandaki küçük yüzler için
# Önce sadece 1024 kullanıyordum, selfie'lerde yüz bulamadı. Yüz o boyut için fazla büyük kalıyordu.
FACE_DET_SIZES = [(128, 128), (1024, 1024)]
FACE_MIN_DET_SCORE = 0.5  # bunun altında yüz sayılmıyor

# Yüz boyutu, yüzün kısa kenarı (2048 piksellik resimde):
FACE_MIN_SIZE_INDEX = 20  # taramada bundan büyük her yüz kaydediliyor, eleme aramada yapılıyor
FACE_MIN_SIZE = 40        # aramada varsayılan alt sınır, küçük yüzlerin vektörü daha az güvenilir
# "Arka plandaki yüzleri de ara" açıkken alt sınır FACE_MIN_SIZE_INDEX'e iniyor

# --- Eşikler (ileride evaluate.py ile netleşecek) ---
# Yüz benzerliği bunun üstündeyse aynı kişi sayıyoruz. İlk denemede (Ephesus, 3 selfie) benim
# fotoğraflarım 0.35-0.60 aldı, şapkalı ve başı eğik olanlar 0.35 civarındaydı. En benzer yabancılar
# 0.22-0.28 arasında kaldı. Selfie ile yarış fotoğrafı arasındaki ışık ve açı farkı skoru düşürüyor.
FACE_SIMILARITY_THRESHOLD = 0.32
OCR_MIN_CONFIDENCE = 0.50         # EasyOCR bundan az eminse numarayı saymıyoruz

# --- Göğüs numarası ---
# Tek haneli okumalar genelde reklam, saat ya da kronometreden geliyor. 6 hane ve üstü de numara olmuyor.
BIB_MIN_DIGITS = 2
BIB_MAX_DIGITS = 5
