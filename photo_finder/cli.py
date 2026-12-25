"""Komut satırı: tarayıcı açmadan tarama, arama ve istatistik.

    python -m photo_finder scan <drive linki> [<link> ...] [--mode photos] [--folders 21k,finish]
    python -m photo_finder search --bib 1234 --selfie ben.jpg [--download sonuclar/]
    python -m photo_finder stats [--selfie ben.jpg] [--source efes]
    python -m photo_finder sources

Arayüzle aynı veritabanını kullanıyor. Terminalde taranan fotoğraflar arayüzde de taranmış görünüyor.
Uzun taramalar için arka planda çalıştırılabilir:

    nohup python -m photo_finder scan <link> > tarama.log 2>&1 &

`search` ve `stats` link istemiyor, veritabanındaki fotoğraflarla çalışıyor.
"""

import argparse
import os
import sys
import time
import tomllib
from collections import Counter
from pathlib import Path

from photo_finder import config, database, download, folders, indexer, search, stats

SECRETS_FILE = config.ROOT_DIR / ".streamlit" / "secrets.toml"
MODE_CHOICES = ("race", "photos")


# ---------------------------------------------------------------- yardımcılar

def load_api_key() -> str | None:
    """Arayüzle aynı sıra: önce ortam değişkeni, sonra .streamlit/secrets.toml."""
    if key := os.environ.get(config.GOOGLE_API_KEY_ENV):
        return key
    if SECRETS_FILE.exists():
        with SECRETS_FILE.open("rb") as f:
            return tomllib.load(f).get(config.GOOGLE_API_KEY_ENV)
    return None


def require_api_key() -> str:
    key = load_api_key()
    if not key:
        sys.exit(f"Google API anahtarı bulunamadı. {config.GOOGLE_API_KEY_ENV} ortam değişkenini tanımla "
                 f"ya da {SECRETS_FILE.relative_to(config.ROOT_DIR)} dosyasına yaz.")
    return key


def scope(conn, args: argparse.Namespace) -> list[download.DriveFile]:
    """search ve stats'ın bakacağı fotoğraflar: indeksteki her şey, --source ve --folders ile daraltılmış."""
    files = database.all_photos(conn)
    keywords = folders.parse_keywords(args.source or "")
    if keywords:
        chosen = [s for s in database.list_sources(conn) if folders.matches_any(s.name, keywords)]
        if not chosen:
            sys.exit(f"'{args.source}' ile eşleşen kayıtlı link yok. Kayıtlı linkler için: python -m photo_finder sources")
        print("Kaynak: " + ", ".join(s.name for s in chosen))
        allowed = database.source_file_ids(conn, (s.folder_id for s in chosen))
        files = [f for f in files if f.id in allowed]
    return filter_folders(files, args.folders)


def filter_folders(files: list[download.DriveFile], keywords_text: str | None) -> list[download.DriveFile]:
    """--folders verildiyse sadece o kelimelerden birini içeren klasörlerdeki fotoğraflar kalır."""
    keywords = folders.parse_keywords(keywords_text or "")
    if not keywords:
        return files
    return [f for f in files if folders.matches_any(f.folder, keywords)]


def load_reference(paths: list[Path]):
    """Selfie'lerden yüz vektörü çıkarır. Model ağır olduğu için import'u burada yapıyoruz."""
    from photo_finder.faces import build_reference
    from photo_finder.images import load_image

    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        sys.exit(f"Dosya bulunamadı: {', '.join(missing)}")
    try:
        reference, used = build_reference([load_image(p) for p in paths])
    except ValueError as exc:
        sys.exit(str(exc))
    if used < len(paths):
        print(f"Uyarı: {len(paths)} fotoğraftan yalnızca {used} tanesinde yüz bulundu.", file=sys.stderr)
    return reference


def format_duration(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours} sa {minutes} dk" if hours else f"{minutes} dk {secs} sn"


def reasons(match: search.Match, threshold: float) -> str:
    parts = []
    if match.bib_match:
        parts.append("numara")
    if match.face_score is not None and match.face_score >= threshold:
        parts.append(f"yüz {match.face_score:.2f}")
        if match.face_size is not None and match.face_size < config.FACE_MIN_SIZE:
            parts.append("arka plan")
    return ", ".join(parts)


# ---------------------------------------------------------------- komutlar

def cmd_scan(args: argparse.Namespace) -> int:
    api_key = require_api_key()
    folder_ids = list(dict.fromkeys(download.parse_folder_id(link) for link in args.links))
    with_prefix = len(folder_ids) > 1  # arayüzle aynı kural, yoksa aynı fotoğrafın klasör adı ikisinde farklı yazılır

    conn = database.connect()
    files_by_id: dict[str, download.DriveFile] = {}
    for folder_id in folder_ids:
        name = download.get_folder_name(folder_id, api_key)
        print(f"Listeleniyor: {name}")
        listed = download.list_drive_images(folder_id, api_key, prefix=name if with_prefix else "")
        database.save_source(conn, folder_id, name, listed)  # link kaybolmasın, tarama yarıda kalsa bile
        for f in listed:
            files_by_id[f.id] = f
    files = filter_folders(list(files_by_id.values()), args.folders)
    if not files:
        print("Taranacak fotoğraf bulunamadı.")
        return 1

    with_ocr = args.mode == "race"
    done = len(database.processed_ids(conn, {f.id for f in files}, with_ocr=with_ocr))
    remaining = len(files) - done
    n_folders = len({f.folder for f in files})
    print(f"{len(files)} fotoğraf, {n_folders} klasör. Taranmış: {done}, kalan: {remaining}.")
    if not remaining:
        print("Hepsi taranmış.")
        return 0
    print(f"Tahmini süre: {format_duration(remaining * config.SCAN_SECONDS_PER_PHOTO[args.mode])}")

    print("Modeller yükleniyor...")
    indexer.load_models(with_ocr=with_ocr)

    from tqdm import tqdm

    errors = []
    start = time.time()
    bar = tqdm(total=remaining, unit="foto", dynamic_ncols=True)
    try:
        for p in indexer.index_drive_files(conn, files, api_key, with_ocr=with_ocr):
            bar.update(1)
            if p.error:
                errors.append(f"{p.file.folder}/{p.file.name}: {p.error}")
                bar.set_postfix(hata=len(errors))
    except KeyboardInterrupt:
        # Her fotoğraf ayrı transaction'da yazıldığı için yarım kalan bir şey yok
        bar.close()
        print("\nDurduruldu. Aynı komutu tekrar çalıştırınca kaldığı yerden devam eder.")
        return 130
    bar.close()

    print(f"Tarama bitti ({format_duration(time.time() - start)}).")
    if errors:
        print(f"{len(errors)} fotoğraf işlenemedi, tekrar çalıştırınca yeniden denenir:")
        for line in errors[:20]:
            print(f"  {line}")
        if len(errors) > 20:
            print(f"  ... ve {len(errors) - 20} tane daha")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    if not (args.bib or args.selfie):
        sys.exit("En az --bib ya da --selfie vermelisin.")
    conn = database.connect()
    files = scope(conn, args)
    by_id = {f.id: f for f in files}
    reference = load_reference(args.selfie) if args.selfie else None
    min_size = config.FACE_MIN_SIZE if args.no_background else config.FACE_MIN_SIZE_INDEX

    if args.expand and reference is not None:
        reference = expand(conn, by_id.keys(), reference, args)
    matches = search.search(conn, by_id.keys(), bib=args.bib, reference=reference,
                            face_threshold=args.threshold, ocr_min_confidence=args.ocr_confidence,
                            min_face_size=min_size)
    if args.bib and (share := search.banner_share(conn, by_id.keys(), args.bib, args.ocr_confidence)):
        print(f"Uyarı: {args.bib} numarası {len(by_id)} fotoğrafın {round(share * len(by_id))} tanesinde okunmuş. "
              "Bu bir koşucu değil, büyük ihtimalle afiş ya da sponsor yazısı. Numara eşleşmeleri yok sayıldı.",
              file=sys.stderr)
    print(f"{len(files)} fotoğraf arasında {len(matches)} eşleşme.")
    for i, m in enumerate(matches[:args.limit], start=1):
        f = by_id[m.file_id]
        path = f"{f.folder}/{f.name}".lstrip("/")  # kök klasördeki fotoğrafların başında / olmasın
        print(f"{i:4}. [{reasons(m, args.threshold)}] {path}")
        print(f"      {f.view_url}")
    if len(matches) > args.limit:
        print(f"... ve {len(matches) - args.limit} tane daha (--limit ile artırabilirsin)")

    if args.download and matches:
        save_originals([by_id[m.file_id] for m in matches], args.download)
    return 0


def expand(conn, file_ids, reference, args: argparse.Namespace):
    reference, used = search.expand_reference(conn, file_ids, reference, bib=args.bib,
                                              face_threshold=args.threshold, ocr_min_confidence=args.ocr_confidence)
    print(f"Referans {used} kesin fotoğrafla güçlendirildi." if used else
          "Güçlendirmek için yeterince kesin fotoğraf yok, sadece selfie kullanılıyor.")
    return reference


def save_originals(files: list[download.DriveFile], target: Path) -> None:
    """Eşleşen fotoğrafların orijinallerini klasöre indirir. Aynı ad iki klasörde varsa karışmasın diye klasör adı da ekleniyor."""
    api_key = require_api_key()
    target.mkdir(parents=True, exist_ok=True)

    def fetch(file: download.DriveFile) -> bytes:
        original = download.DriveFile(file.id, file.name, file.folder)  # thumbnail'sız kopya orijinali indiriyor
        return download.fetch_image_bytes(original, api_key, session=download.thread_session())

    saved = 0
    for file, data in indexer.prefetch(files, fetch, config.DOWNLOAD_WORKERS):
        if isinstance(data, Exception):
            print(f"  indirilemedi: {file.name}: {data}", file=sys.stderr)
            continue
        name = f"{file.folder}/{file.name}".strip("/").replace("/", "__")
        (target / name).write_bytes(data)
        saved += 1
    print(f"{saved} fotoğraf indirildi: {target}")


def cmd_stats(args: argparse.Namespace) -> int:
    conn = database.connect()
    files = scope(conn, args)
    ids = [f.id for f in files]
    if not ids:
        print("İndekste fotoğraf yok.")
        return 1
    status = database.scan_status(conn, ids)
    n_ocr = sum(ocr for ocr, _ in status.values())
    n_faces_done = sum(fc for _, fc in status.values())

    print("FOTOĞRAFLAR")
    print(f"  {len(ids)} fotoğraf, {len({f.folder for f in files})} klasör")
    print(f"  yüz analizi yapılmış: {n_faces_done}, numara okunmuş: {n_ocr}")
    top_groups = Counter(f.folder.split("/", 1)[0] or folders.ROOT_LABEL for f in files)
    for name, n in top_groups.most_common():
        print(f"    {name}: {n}")

    face_ids, sizes, _ = database.load_faces(conn, ids)
    per_photo = stats.per_photo_counts(face_ids, ids)
    no_face = sum(1 for n in per_photo.values() if n == 0)
    print("\nYÜZLER")
    print(f"  {len(face_ids)} yüz, fotoğraf başına ortalama {len(face_ids) / len(ids):.1f}")
    print(f"  yüz bulunmayan fotoğraf: {no_face} (%{100 * no_face / len(ids):.0f})")
    print(f"  yüz boyutu (piksel, {config.FACE_MIN_SIZE} altı arka plan sayılıyor):")
    print(stats.bar_chart(stats.histogram(sizes, [20, 40, 80, 160, 320])))

    readings = database.load_bibs(conn, ids)
    confident = [r for r in readings if r[2] >= args.ocr_confidence]
    with_bib = len({fid for fid, _, _ in confident})
    print("\nNUMARALAR")
    print(f"  {len(readings)} okuma (eşiksiz), güveni {args.ocr_confidence:g} üstü: {len(confident)}")
    print(f"  en az bir numara okunan fotoğraf: {with_bib} (%{100 * with_bib / len(ids):.0f})")
    print("  okuma güveni:")
    print(stats.bar_chart(stats.histogram([c for _, _, c in readings], [0, 0.2, 0.4, 0.6, 0.8, 0.9])))
    print(f"  en çok görülen numaralar (en az {config.BANNER_MIN_PHOTOS} fotoğrafta ve her 100 fotoğraftan "
          f"{100 * config.BANNER_MIN_SHARE:g} ya da daha fazlasında görülen afiş sayılıyor):")
    for number, n in stats.top_bibs(readings, args.ocr_confidence):
        mark = "  <- afiş, aramada yok sayılıyor" if search.is_banner(n, len(ids)) else ""
        print(f"    {number}: {n} fotoğraf{mark}")

    if args.selfie:
        reference = load_reference(args.selfie)
        if args.expand:
            reference = expand(conn, ids, reference, args)
        face_ids, sizes, embeddings = database.load_faces(conn, ids, min_size=config.FACE_MIN_SIZE_INDEX)
        best = search.best_faces(face_ids, sizes, embeddings @ reference)
        scores = [score for score, _ in best.values()]
        summary = stats.score_summary(scores, args.threshold)
        print("\nSELFIE BENZERLİĞİ (fotoğraf başına en benzer yüz)")
        print("  Bu bir olasılık değil, iki yüzün benzerlik skoru. Sağdaki küçük tepe sen, soldaki yığın yabancılar.")
        print(stats.bar_chart(stats.histogram(scores, [x / 20 for x in range(-2, 17)])))
        print(f"  yüzlü fotoğraf: {summary['photos']}, eşik {args.threshold:g} üstü: {summary['above']}")
        print(f"  medyan {summary['median']:.2f}, en yüksek %1: {summary['p99']:.2f}, en yüksek: {summary['max']:.2f}")
    return 0


def cmd_sources(args: argparse.Namespace) -> int:
    sources = database.list_sources(database.connect())
    if not sources:
        print("Kayıtlı link yok. Linkler arayüzde girildiğinde ya da scan ile tarandığında kaydediliyor.")
        return 0
    for src in sources:
        print(f"{src.name}")
        print(f"  {src.link}")
        print(f"  {src.n_scanned}/{src.n_photos} fotoğraf taranmış · ilk: {src.first_seen[:10]} · son: {src.last_seen[:10]}")
    return 0


# ---------------------------------------------------------------- argümanlar

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m photo_finder", description="Yarış ve etkinlik fotoğraflarında kişi bulma.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_folders(p):
        p.add_argument("--folders", metavar="KELİMELER",
                       help="sadece bu kelimeleri içeren klasörler, virgülle ayır (örn. 21k,finish)")

    def add_scope(p):
        add_folders(p)
        p.add_argument("--source", metavar="KELİMELER",
                       help="sadece adı bu kelimeleri içeren kayıtlı linkler (örn. efes). Numara yarışa özgü, "
                            "farklı yarışlarda aynı numara başka kişilerin")

    def add_thresholds(p):
        p.add_argument("--threshold", type=float, default=config.FACE_SIMILARITY_THRESHOLD,
                       help=f"yüz benzerlik eşiği (varsayılan {config.FACE_SIMILARITY_THRESHOLD})")
        p.add_argument("--ocr-confidence", type=float, default=config.OCR_MIN_CONFIDENCE,
                       help=f"numara okuma güven eşiği (varsayılan {config.OCR_MIN_CONFIDENCE})")

    def add_expand(p):
        p.add_argument("--expand", action="store_true",
                       help="kesin bulunan fotoğraflardaki yüzü selfie'ye ekleyip tekrar ara (query expansion)")

    p = sub.add_parser("scan", help="Drive klasörlerini tarayıp indekse ekler")
    p.add_argument("links", nargs="+", metavar="LİNK", help="Drive klasör linkleri (aynı etkinliğin birden fazla linki olabilir)")
    p.add_argument("--mode", choices=MODE_CHOICES, default="race",
                   help="race: numara ve yüz, photos: sadece yüz (daha hızlı)")
    add_folders(p)
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("search", help="indekste numara ya da yüzle arar")
    p.add_argument("--bib", help="göğüs numarası")
    p.add_argument("--selfie", nargs="+", type=Path, metavar="DOSYA", help="yüzünün net göründüğü 1-3 fotoğraf")
    p.add_argument("--no-background", action="store_true", help="arka plandaki küçük yüzleri arama")
    p.add_argument("--limit", type=int, default=50, help="en fazla kaç sonuç yazılsın (varsayılan 50)")
    p.add_argument("--download", type=Path, metavar="KLASÖR", help="eşleşen fotoğrafların orijinallerini buraya indir")
    add_scope(p)
    add_thresholds(p)
    add_expand(p)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("stats", help="indeks istatistikleri ve selfie skor dağılımı")
    p.add_argument("--selfie", nargs="+", type=Path, metavar="DOSYA",
                   help="verilirse bu yüzün skor dağılımı da gösterilir (eşik seçmek için)")
    p.add_argument("--bib", help="--expand ile: bu numarası tutan fotoğraflar da kesin sayılır")
    add_scope(p)
    add_thresholds(p)
    add_expand(p)
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("sources", help="kayıtlı Drive linkleri ve ne kadarının tarandığı")
    p.set_defaults(func=cmd_sources)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except download.DriveError as exc:
        sys.exit(str(exc))
