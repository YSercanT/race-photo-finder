"""Değerlendirme için etiketleme: aday fotoğraflara "ben varım / yokum" demek.

Akış: yarışı seç, selfie ve numaranı ver, gelen fotoğraflarda kendini işaretle. Her sayfa kaydedilince
data/labels/<yarış>.csv dosyasına yazılıyor, istediğin zaman bırakıp devam edebilirsin.

Skorlar ve eşleşme sebepleri bilerek gösterilmiyor, fotoğraflar da karışık sırada geliyor. Etiket
modelin ne dediğinden bağımsız olmalı, yoksa ölçtüğümüz şey modelin kendisiyle ne kadar uyuştuğu olur.
"""

import streamlit as st

from photo_finder import config, database, labels, search
from photo_finder.ui import get_api_key, list_folder, preview, reference_from_selfies

PAGE_SIZE = 12
GRID_COLUMNS = 4

st.set_page_config(page_title="Etiketle · Photo Finder", page_icon=":material/label:", layout="wide")
st.title("Etiketle")
st.caption("Değerlendirme için hangi fotoğraflarda olduğunu işaretle. Selfie'nle ve numaranla gevşek bir arama "
           "yapılıyor, buna havuz dışından rastgele fotoğraflar da ekleniyor. Skorlar bilerek gösterilmiyor.")

api_key = get_api_key()
if not api_key:
    st.info("Önizlemeler için Google API anahtarı gerekiyor.")
    st.stop()

conn = database.connect()
sources = database.list_sources(conn)
if not sources:
    st.info("Kayıtlı yarış yok. Önce ana sayfada yarışın Drive linkini gir. Fotoğraflar taranmışsa yeniden "
            "taranmaz, sadece link kaydedilir.")
    st.stop()

# ---------------------------------------------------------------- yarış ve kişi

source = st.selectbox("Yarış", sources, format_func=lambda s: f"{s.name} ({s.n_scanned}/{s.n_photos} taranmış)")
files = {f.id: f for f in list_folder(source.folder_id, api_key, with_prefix=False)}  # önizleme linkleri için
scanned = sorted(database.processed_ids(conn, files.keys(), with_ocr=False))
if not scanned:
    st.warning("Bu yarışın fotoğrafları henüz taranmamış.")
    st.stop()

path = labels.label_path(source.name)
existing = labels.load_labels(path)

left, right = st.columns([2, 1])
selfies = left.file_uploader("Selfie (yüzünün net göründüğü 1-3 fotoğraf)", type=["jpg", "jpeg", "png", "webp"],
                             accept_multiple_files=True)
bib = right.text_input("Göğüs numaran (varsa)", placeholder="1234")
if not (selfies or bib):
    st.stop()

reference = None
if selfies:
    try:
        reference, _ = reference_from_selfies(tuple(s.getvalue() for s in selfies))
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

# Gevşek arama: düşük yüz eşiği, her güvende numara, arka plan yüzleri dahil. Benim olabilecek her şey gelsin.
candidates = search.search(conn, scanned, bib=bib or None, reference=reference,
                           face_threshold=config.EVAL_CANDIDATE_THRESHOLD, ocr_min_confidence=0.0,
                           min_face_size=config.FACE_MIN_SIZE_INDEX)
pool = labels.build_pool((m.file_id for m in candidates), scanned, seed=source.folder_id)
todo = [(fid, kind) for fid, kind in pool if fid not in existing]

# ---------------------------------------------------------------- ilerleme

done = len(pool) - len(todo)
n_me = sum(row["is_me"] == "1" for row in existing.values())
c1, c2, c3, c4 = st.columns(4)
c1.metric("Havuz", len(pool), help=f"{len(candidates)} aday ve {len(pool) - len(candidates)} rastgele fotoğraf")
c2.metric("Etiketlenen", done)
c3.metric("Kalan", len(todo))
c4.metric("Sen olan", n_me)
st.progress(done / len(pool) if pool else 1.0)
shown_path = path.relative_to(config.ROOT_DIR) if path.is_relative_to(config.ROOT_DIR) else path
st.caption(f"Etiket dosyası: `{shown_path}`")

if not todo:
    st.success("Bu yarışın havuzunun hepsi etiketlendi.")
else:
    page = todo[:PAGE_SIZE]
    st.markdown(f"#### Bu sayfada olduğun fotoğrafları işaretle ({len(page)} fotoğraf)")
    st.caption("İşaretlemediklerin \"ben yokum\" olarak kaydedilir. Arka planda küçük de olsa sen varsan işaretle.")
    with st.form("labels", border=False):
        columns = st.columns(GRID_COLUMNS)
        for i, (fid, _) in enumerate(page):
            file = files[fid]
            with columns[i % GRID_COLUMNS]:
                st.image(preview(file, api_key), channels="BGR", width="stretch")
                st.checkbox("Ben varım", key=f"me::{fid}")
                st.markdown(f"<small>[Büyük aç]({file.view_url})</small>", unsafe_allow_html=True)
        if st.form_submit_button("Kaydet ve sonraki sayfa", type="primary", width="stretch"):
            for fid, kind in page:
                file = files[fid]
                existing[fid] = {"file_id": fid, "folder": file.folder, "name": file.name,
                                 "is_me": "1" if st.session_state.get(f"me::{fid}") else "0", "pool": kind}
            labels.save_labels(path, existing)
            st.rerun()

# ---------------------------------------------------------------- düzeltme

mine = [fid for fid, row in existing.items() if row["is_me"] == "1" and fid in files]
if mine:
    with st.expander(f"\"Ben varım\" dediklerin ({len(mine)}), yanlış işaretlediysen buradan düzelt"):
        columns = st.columns(6)
        for i, fid in enumerate(mine):
            with columns[i % 6]:
                st.image(preview(files[fid], api_key), channels="BGR", width="stretch")
                if st.button("Ben değilim", key=f"undo::{fid}", width="stretch"):
                    existing[fid]["is_me"] = "0"
                    labels.save_labels(path, existing)
                    st.rerun()
