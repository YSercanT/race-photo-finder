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

# --- Referansı etkinlik fotoğraflarıyla güçlendirme (query expansion) ---
# Selfie ile yarış fotoğrafı arasında ışık, açı ve ifade farkı var. Kesin bulduğumuz yarış fotoğraflarındaki
# yüzü referansa katınca diğer yarış fotoğraflarına daha çok benziyor. "Kesin" iki şekilde oluyor:
#   - numara tutuyor ve yüz de eşiği geçiyor (iki bağımsız işaret aynı fotoğrafı gösteriyor)
#   - ya da yüz skoru tek başına çok yüksek. Yabancılar ilk denemede 0.28'i geçmedi, 0.50 güvenli bir pay bırakıyor
EXPANSION_SEED_SCORE = 0.50
EXPANSION_MAX_SEEDS = 10       # en emin 10 fotoğraf yeter, fazlası yanlış bir tohumun riskini artırıyor
EXPANSION_SELFIE_WEIGHT = 0.5  # yeni referansın yarısı selfie'den gelsin, referans selfie'den fazla uzaklaşmasın

# --- Afiş numaraları ---
# Bir numara fotoğrafların bu kadarında okunduysa koşucu değil afiş, sponsor ya da finiş takı yazısıdır.
# İlk yarışta "04" fotoğrafların %10'unda, "8365" %4.5'inde çıktı. En çok fotoğrafı olan koşucu %1'i geçmedi.
# En az BANNER_MIN_PHOTOS şartı küçük seçimler için: 100 fotoğraflık finiş klasöründe 10 kez görünen biri %10 eder.
BANNER_MIN_SHARE = 0.03
BANNER_MIN_PHOTOS = 30

# --- Etiketleme ---
# Aday havuzu için gevşek arama. Gerçek eşik 0.32, bunun epey altına inip benim olabilecek her fotoğrafı topluyoruz.
EVAL_CANDIDATE_THRESHOLD = 0.20
EVAL_RANDOM_SAMPLE = 100  # havuz dışından rastgele kaç fotoğraf etiketlenecek, havuzun neyi kaçırdığını görmek için
