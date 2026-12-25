"""Streamlit arayüzü. Çalıştırmak için: streamlit run app.py"""

import os
import time
import zipfile
from collections import Counter, deque
from io import BytesIO

import numpy as np
import streamlit as st

from photo_finder import config, database, download, faces, folders, indexer, search
from photo_finder.images import load_image

PAGE_SIZE = 24
GRID_COLUMNS = 4

MODES = {
    "race": "Yarış fotoğrafları",
    "photos": "Normal fotoğraflar",
}
MODE_INFO = {
    "race": "Göğüs numarası ve yüz tanıma birlikte kullanılır. Numarası görünmeyen fotoğraflar yüzden, "
            "yüzü görünmeyenler numaradan bulunur.",
    "photos": "Yalnızca yüz tanıma kullanılır; düğün, mezuniyet, gezi ve etkinlik albümleri için uygundur. "
              "Numara okunmadığı için tarama yaklaşık 2-3 kat daha hızlıdır.",
}
FOLDER_HINTS = {"race": "21k, finish, pazar", "photos": "düğün, kına, 2024"}

st.set_page_config(page_title="Photo Finder", page_icon=":material/photo_camera:", layout="wide")


# ---------------------------------------------------------------- yardımcılar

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


def build_zip(files: list[download.DriveFile], api_key: str) -> bytes:
    """Fotoğrafların orijinallerini paralel indirip bellekte tek bir ZIP'e koyar."""
    def fetch_original(file: download.DriveFile) -> bytes:
        # Thumbnail linki olmayan bir kopya verince fetch_image_bytes direkt orijinali indiriyor
        original = download.DriveFile(file.id, file.name, file.folder)
        return download.fetch_image_bytes(original, api_key, session=download.thread_session())

    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:  # JPEG zaten sıkıştırılmış, tekrar uğraşmaya gerek yok
        for file, data in indexer.prefetch(files, fetch_original, config.DOWNLOAD_WORKERS):
            if isinstance(data, bytes):
                name = f"{file.folder}/{file.name}".strip("/").replace("/", "__")
                archive.writestr(name, data)
    return buffer.getvalue()


def folder_key(folder: str) -> str:
    return f"folder::{folder}"


def set_folders(paths: list[str], value: bool) -> None:
    """Butonlar bunu callback olarak çağırıyor. Callback'ler widget'lar çizilmeden önce çalıştığı için
    onay kutularının değerini buradan değiştirebiliyoruz."""
    for path in paths:
        st.session_state[folder_key(path)] = value


def add_link(link: str) -> None:
    """Kayıtlı linklerden birini metin kutusuna ekler. Callback olduğu için kutu çizilmeden önce çalışıyor."""
    current = st.session_state.get("links_text", "").strip()
    if link not in current:
        st.session_state["links_text"] = f"{current}\n{link}".strip()


def add_person() -> None:
    st.session_state.people.append(st.session_state.next_person)
    st.session_state.next_person += 1


def remove_person(uid: int) -> None:
    st.session_state.people.remove(uid)


def show_more(key: str) -> None:
    st.session_state[f"shown::{key}"] = st.session_state.get(f"shown::{key}", PAGE_SIZE) + PAGE_SIZE


def format_duration(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} sa {minutes} dk"
    return f"{minutes} dk {secs} sn" if minutes else f"{secs} sn"


def section(number: int, title: str):
    box = st.container(border=True)
    box.markdown(f"#### {number}. {title}")
    return box


def match_badges(match: search.Match, threshold: float) -> str:
    badges = []
    if match.bib_match:
        badges.append(":blue-badge[Numara]")
    if match.face_score is not None and match.face_score >= threshold:
        badges.append(f":green-badge[Yüz {match.face_score:.2f}]")
        if match.face_size is not None and match.face_size < config.FACE_MIN_SIZE:
            badges.append(":gray-badge[Arka plan]")
    return " ".join(badges)


def gallery(key: str, items: list[tuple[download.DriveFile, str]], api_key: str) -> None:
    """Sonuçları sayfa sayfa gösterir, istenirse ZIP olarak indirtir. items: [(fotoğraf, rozetler), ...]"""
    if not items:
        st.info("Bu aramada fotoğraf bulunamadı. Benzerlik eşiğini düşürmeyi ya da başka klasörler seçmeyi deneyebilirsin.")
        return

    shown = st.session_state.get(f"shown::{key}", PAGE_SIZE)
    top_left, top_right = st.columns([3, 2], vertical_alignment="center")
    top_left.markdown(f"**{len(items)}** fotoğraf")

    # ZIP'i sadece butona basılınca hazırlıyoruz. Orijinaller birkaç MB, her yenilemede indirmek çok pahalı olurdu.
    zip_state = st.session_state.get(f"zip::{key}")
    ids = tuple(photo.id for photo, _ in items)
    with top_right:
        if zip_state and zip_state[0] == ids:
            st.download_button("ZIP olarak indir", zip_state[1], file_name=f"{key}.zip",
                               mime="application/zip", width="stretch", key=f"dl::{key}")
        elif st.button(f"ZIP hazırla ({len(items)} fotoğraf, orijinal boyut)", key=f"mkzip::{key}",
                       width="stretch"):
            with st.spinner("Orijinal fotoğraflar indiriliyor..."):
                st.session_state[f"zip::{key}"] = (ids, build_zip([p for p, _ in items], api_key))
            st.rerun()

    columns = st.columns(GRID_COLUMNS)
    for i, (photo, badges) in enumerate(items[:shown]):
        with columns[i % GRID_COLUMNS]:
            st.image(preview(photo, api_key), channels="BGR", width="stretch")
            st.markdown(f"{badges}  \n<small>{photo.folder}/{photo.name}</small> · "
                        f"[Drive'da aç]({photo.view_url})", unsafe_allow_html=True)
    if shown < len(items):
        st.button(f"Daha fazla göster ({len(items) - shown} fotoğraf daha)", key=f"more::{key}",
                  on_click=show_more, args=(key,), width="stretch")


# ---------------------------------------------------------------- başlık, mod ve ayarlar

api_key = get_api_key()

st.title("Photo Finder")
mode = st.segmented_control("Fotoğraf türü", list(MODES), format_func=MODES.get, default="race",
                            required=True, key="mode", label_visibility="collapsed")
race_mode = mode == "race"
st.caption(MODE_INFO[mode])

# Kenar çubuğunu moddan sonra çiziyoruz ki numara ayarı sadece yarış modunda çıksın
with st.sidebar:
    st.markdown("### Arama ayarları")
    threshold = st.slider("Yüz benzerlik eşiği", 0.20, 0.80, config.FACE_SIMILARITY_THRESHOLD, 0.01,
                          help="Düşük değer daha fazla fotoğraf getirir ama yanlış eşleşmeler artar. "
                               "Yüksek değer daha seçicidir.")
    include_background = st.toggle(
        "Arka plandaki yüzleri de ara", value=True,
        help="Başka birinin fotoğrafında arka planda kalmış olabilirsin. Küçük yüzler daha az net olduğu için "
             "yanlış eşleşme biraz artabilir; bu sonuçlar “Arka plan” etiketiyle gösterilir.")
    expand = st.toggle(
        "Bulunan fotoğraflarla aramayı güçlendir", value=False,
        help="Kesin bulunan fotoğraflardaki yüzün (numarası da tutan ya da çok yüksek skorlu) selfie'ye "
             "eklenip aramanın tekrarlanması. Selfie'nin ışığı ve açısı yarış fotoğraflarından farklı olduğu "
             "için kaçan fotoğrafları yakalayabilir.")
    ocr_confidence = config.OCR_MIN_CONFIDENCE
    if race_mode:
        ocr_confidence = st.slider(
            "Numara okuma güven eşiği", 0.10, 0.95, config.OCR_MIN_CONFIDENCE, 0.05,
            help="Yalnızca bu güvenin üzerinde okunan numaralar dikkate alınır. Düşürürsen bulanık numaralar "
                 "da gelir, ancak yanlış okumalar artar.")

min_face_size = config.FACE_MIN_SIZE_INDEX if include_background else config.FACE_MIN_SIZE

if not api_key:
    st.info("Başlamak için sol paneldeki kutuya Google API anahtarını gir ya da GOOGLE_API_KEY ortam değişkenini tanımla.")
    st.stop()

# ---------------------------------------------------------------- 1. kaynak

conn = database.connect()

with section(1, "Fotoğraflar nerede?"):
    links_text = st.text_area(
        "Google Drive klasör linkleri",
        placeholder="https://drive.google.com/drive/folders/...\nAynı etkinliğin birden fazla linki varsa her birini ayrı satıra yaz.",
        height=90, label_visibility="collapsed", key="links_text",
    )
    saved_sources = database.list_sources(conn)
    if saved_sources:
        with st.expander(f"Daha önce kullanılan linkler ({len(saved_sources)})"):
            for src in saved_sources:
                info, add = st.columns([5, 1], vertical_alignment="center")
                info.markdown(f"**{src.name}** · {src.n_scanned}/{src.n_photos} taranmış · "
                              f"son: {src.last_seen[:10]}  \n<small>[{src.link}]({src.link})</small>",
                              unsafe_allow_html=True)
                add.button("Ekle", key=f"src::{src.folder_id}", on_click=add_link, args=(src.link,),
                           width="stretch")
    try:
        folder_ids = list(dict.fromkeys(
            download.parse_folder_id(line) for line in links_text.splitlines() if line.strip()))
        files_by_id: dict[str, download.DriveFile] = {}
        for folder_id in folder_ids:
            for f in list_folder(folder_id, api_key, with_prefix=len(folder_ids) > 1):
                files_by_id[f.id] = f  # aynı fotoğraf iki linkte birden varsa bir kez sayılsın
    except download.DriveError as exc:
        st.error(str(exc))
        st.stop()
    if not folder_ids:
        st.stop()
    files = list(files_by_id.values())
    if not files:
        st.warning("Bu klasörlerde fotoğraf bulunamadı.")
        st.stop()
    counts = Counter(f.folder for f in files)
    m1, m2, m3 = st.columns(3)
    m1.metric("Fotoğraf", f"{len(files):,}".replace(",", "."))
    m2.metric("Klasör", len(counts))
    m3.metric("Link", len(folder_ids))

# ---------------------------------------------------------------- 2. klasörler

all_folders = sorted(counts)
groups = folders.group_folders(all_folders)

with section(2, "Hangi klasörler taransın?"):
    st.caption("Yalnızca ilgilendiğin klasörleri seç. Tarama süresi, seçilen fotoğraf sayısıyla orantılıdır.")
    col_kw, col_add, col_remove, col_all, col_none = st.columns([4, 1.4, 1.4, 1, 1], vertical_alignment="bottom")
    keywords = folders.parse_keywords(col_kw.text_input(
        "Anahtar kelimeyle toplu seçim (virgülle ayır)", placeholder=FOLDER_HINTS[mode],
        key="folder_keywords"))  # sabit key şart, yoksa mod değişince placeholder ile birlikte yazılan da siliniyor
    matching = [f for f in all_folders if folders.matches_any(f, keywords)] if keywords else []
    col_add.button(f"Eşleşenleri seç ({len(matching)})", on_click=set_folders, args=(matching, True),
                   disabled=not matching, width="stretch")
    col_remove.button("Eşleşenleri kaldır", on_click=set_folders, args=(matching, False),
                      disabled=not matching, width="stretch")
    col_all.button("Tümü", on_click=set_folders, args=(all_folders, True), width="stretch")
    col_none.button("Hiçbiri", on_click=set_folders, args=(all_folders, False), width="stretch")

    selected_folders = []
    # Klasör çoksa liste sayfayı uzatmasın diye kendi içinde kayan bir alana koyuyoruz
    folder_area = st.container(height=420) if len(groups) > 6 else st.container()
    with folder_area:
        for top, paths in groups.items():
            n_photos = sum(counts[p] for p in paths)
            # Başlık sabit kalmalı. Streamlit paneli başlığından tanıyor; içine seçili sayısı gibi değişen
            # bir şey yazarsak her tıklamada panel kapanıyor. O yüzden sayaç panelin içinde.
            with st.expander(f"{top} ({len(paths)} klasör, {n_photos} fotoğraf)"):
                if len(paths) > 1:
                    n_selected = sum(st.session_state.get(folder_key(p), False) for p in paths)
                    c1, c2, c3 = st.columns([1, 1, 3], vertical_alignment="center")
                    c1.button("Hepsini seç", key=f"all::{top}", on_click=set_folders, args=(paths, True))
                    c2.button("Hiçbirini", key=f"none::{top}", on_click=set_folders, args=(paths, False))
                    c3.caption(f"{n_selected}/{len(paths)} klasör seçili")
                for path in paths:
                    if st.checkbox(folders.label(path, top if top != folders.ROOT_LABEL else "", counts),
                                   key=folder_key(path)):
                        selected_folders.append(path)

    if selected_folders:
        per_group = Counter(path.split("/", 1)[0] or folders.ROOT_LABEL for path in selected_folders)
        st.caption("Seçili: " + ", ".join(f"{top} ({n})" for top, n in per_group.items()))

selected_files = [f for f in files if f.folder in set(selected_folders)]
selected_ids = {f.id for f in selected_files}

# ---------------------------------------------------------------- 3. tarama

with section(3, "Tarama"):
    done = len(database.processed_ids(conn, selected_ids, with_ocr=race_mode))
    remaining = len(selected_ids) - done
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Seçili", len(selected_ids))
    s2.metric("Taranmış", done)
    s3.metric("Kalan", remaining)
    s4.metric("Tahmini süre", format_duration(remaining * config.SCAN_SECONDS_PER_PHOTO[mode]) if remaining else "-")

    if not selected_ids:
        st.caption("Taramaya başlamak için yukarıdan en az bir klasör seç.")
    elif not remaining:
        st.caption("Seçili fotoğrafların hepsi taranmış, aramaya geçebilirsin.")
    elif st.button(f"Taramayı başlat ({remaining} fotoğraf)", type="primary"):
        # Modelleri süreyi ölçmeye başlamadan yüklüyoruz, yoksa ilk fotoğrafa 1 dakika ekleniyor ve tahmin saatler çıkıyor
        with st.spinner("Modeller yükleniyor (ilk açılışta yaklaşık 1 dakika sürer)..."):
            indexer.load_models(with_ocr=race_mode)
        bar = st.progress(0.0)
        error_box = st.empty()
        errors = []
        start = time.time()
        recent = deque(maxlen=30)  # kalan süreyi son 30 fotoğrafın hızına göre hesaplıyoruz
        for p in indexer.index_drive_files(conn, selected_files, api_key, with_ocr=race_mode):
            recent.append(time.time())
            per_photo = (recent[-1] - recent[0]) / (len(recent) - 1) if len(recent) > 1 else 0
            bar.progress(p.done / p.total, text=f"{p.done}/{p.total} · kalan ~{format_duration(per_photo * (p.total - p.done))}"
                                                f" · {p.file.folder}/{p.file.name}")
            if p.error:
                errors.append(f"{p.file.folder}/{p.file.name}: {p.error}")
                # Hataları hemen gösteriyoruz. Bir keresinde sona bırakınca bir saat kimse fark etmedi.
                error_box.warning(f"{len(errors)} fotoğraf işlenemedi. Son hata: {p.error}")
        bar.empty()
        st.success(f"Tarama tamamlandı ({format_duration(time.time() - start)}).")
        if errors:
            with st.expander(f"{len(errors)} fotoğraf işlenemedi"):
                st.code("\n".join(errors))
        st.rerun()

if not selected_ids:
    st.stop()

# ---------------------------------------------------------------- 4. kişiler

if "people" not in st.session_state:
    st.session_state.people = [0]
    st.session_state.next_person = 1

people_input = []  # [(uid, isim, numara, fotoğraflar)]
with section(4, "Kimi arıyoruz?"):
    st.caption("Birden fazla kişi ekleyebilirsin (arkadaşlar, aile, koşu kulübü). Her kişi için yüzün net "
               "göründüğü 1-3 fotoğraf yeterli. Aynı etkinlikten bir fotoğraf eklersen eşleşme belirgin şekilde iyileşir."
               + (" Göğüs numarası isteğe bağlıdır." if race_mode else ""))
    uids = st.session_state.people
    cards = st.columns(min(len(uids), 3))
    for i, uid in enumerate(uids):
        with cards[i % len(cards)].container(border=True):
            head, remove = st.columns([4, 1], vertical_alignment="bottom")
            name = head.text_input("İsim", value="Ben" if uid == 0 else f"Kişi {uid + 1}", key=f"name::{uid}")
            if len(uids) > 1:
                remove.button("Kaldır", key=f"rm::{uid}", on_click=remove_person, args=(uid,))
            bib = st.text_input("Göğüs numarası", placeholder="1234", key=f"bib::{uid}") if race_mode else ""
            selfies = st.file_uploader("Fotoğraflar", type=["jpg", "jpeg", "png", "webp"],
                                       accept_multiple_files=True, key=f"selfies::{uid}")
            people_input.append((uid, name.strip() or f"Kişi {uid + 1}", bib, selfies))
    st.button("Kişi ekle", on_click=add_person)

# ---------------------------------------------------------------- 5. sonuçlar

results: dict[str, list[search.Match]] = {}
problems = []
notes = []
for uid, name, bib, selfies in people_input:
    reference = None
    if selfies:
        try:
            reference, n_used = reference_from_selfies(tuple(s.getvalue() for s in selfies))
            if n_used < len(selfies):
                problems.append(f"{name}: {len(selfies)} fotoğraftan yalnızca {n_used} tanesinde yüz bulundu, arama bunlarla yapılıyor.")
        except ValueError as exc:
            problems.append(f"{name}: {exc}")
    if not (bib or reference is not None):
        continue
    if expand and reference is not None:
        reference, n_seeds = search.expand_reference(conn, selected_ids, reference, bib=bib or None,
                                                     face_threshold=threshold, ocr_min_confidence=ocr_confidence)
        notes.append(f"{name}: arama {n_seeds} kesin fotoğrafla güçlendirildi." if n_seeds else
                     f"{name}: güçlendirmek için yeterince kesin fotoğraf bulunamadı, sadece selfie kullanıldı.")
    label = name if name not in results else f"{name} ({uid + 1})"  # iki kişiye aynı isim yazılırsa karışmasın
    if bib and (share := search.banner_share(conn, selected_ids, bib, ocr_confidence)):
        problems.append(f"{name}: {bib} numarası seçili {len(selected_ids)} fotoğrafın "
                        f"{round(share * len(selected_ids))} tanesinde okunmuş. Bu bir koşucu değil, büyük ihtimalle "
                        "afiş ya da sponsor yazısı. Numara eşleşmeleri yok sayıldı.")
    results[label] = search.search(conn, selected_ids, bib=bib or None, reference=reference,
                                   face_threshold=threshold, ocr_min_confidence=ocr_confidence,
                                   min_face_size=min_face_size)

with section(5, "Sonuçlar"):
    for problem in problems:
        st.warning(problem)
    for note in notes:
        st.caption(note)
    if not results:
        st.info("Sonuçları görmek için en az bir kişiye fotoğraf" + (" ya da göğüs numarası" if race_mode else "") + " ekle.")
        st.stop()

    def items_for(matches: list[search.Match]) -> list[tuple[download.DriveFile, str]]:
        return [(files_by_id[m.file_id], match_badges(m, threshold)) for m in matches if m.file_id in files_by_id]

    if len(results) == 1:
        (name, matches), = results.items()
        gallery(f"p-{name}", items_for(matches), api_key)
    else:
        together_ids = search.together(results)
        tabs = st.tabs([f"{name} ({len(matches)})" for name, matches in results.items()]
                       + [f"Birlikte ({len(together_ids)})"])
        for tab, (name, matches) in zip(tabs, results.items()):
            with tab:
                gallery(f"p-{name}", items_for(matches), api_key)
        with tabs[-1]:
            st.caption("Aradığın herkesin aynı karede olduğu fotoğraflar.")
            by_person = {name: {m.file_id: m for m in matches} for name, matches in results.items()}
            gallery("together", [
                (files_by_id[fid], " ".join(f"**{name}** {match_badges(by_person[name][fid], threshold)}"
                                            for name in results))
                for fid in together_ids if fid in files_by_id
            ], api_key)
