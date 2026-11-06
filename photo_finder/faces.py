"""InsightFace ile yüz bulma ve yüz vektörü (embedding) çıkarma."""

import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from photo_finder import config


@dataclass(frozen=True)
class Face:
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2), piksel cinsinden
    det_score: float                 # modelin bunun yüz olduğundan ne kadar emin olduğu
    embedding: np.ndarray            # 512 sayılık vektör, uzunluğu 1 olacak şekilde normalize

    @property
    def size(self) -> int:
        """Yüzün kısa kenarı, piksel."""
        x1, y1, x2, y2 = self.bbox
        return min(x2 - x1, y2 - y1)


@lru_cache(maxsize=1)
def get_app():
    """InsightFace modelini bir kez yükler, bibs.get_reader ile aynı mantık."""
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(
        name=config.FACE_MODEL,
        # Bize sadece yüz bulma ve tanıma lazım. Yaş, cinsiyet gibi modelleri yüklemeyince hızlanıyor.
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1, det_size=config.FACE_DET_SIZES)
    return app


def detect_faces(image: np.ndarray) -> list[Face]:
    """Resimdeki yüzleri bulur, arka plandakiler dahil. Çok küçük ve belirsiz olanları atar."""
    faces = []
    for f in get_app().get(image):
        face = Face(
            bbox=tuple(int(v) for v in f.bbox),
            det_score=float(f.det_score),
            embedding=f.normed_embedding.astype(np.float32),
        )
        if face.det_score >= config.FACE_MIN_DET_SCORE and face.size >= config.FACE_MIN_SIZE_INDEX:
            faces.append(face)
    return faces


def cosine_similarity(query: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
    """Vektörler normalize olduğu için cosine similarity düz bir nokta çarpımına iniyor.

    query (512,) ve embeddings (N, 512) alır, -1 ile 1 arası N skor döner.
    Tek matris çarpımı, 15 bin yüzde bile milisaniyeler sürüyor.
    """
    return embeddings @ query


def average_embedding(embeddings: list[np.ndarray]) -> np.ndarray:
    """Birkaç referans fotoğrafın vektörünü tek vektörde birleştirir.

    Ortalama almak tek bir fotoğraftaki ışık ya da açı şansını yumuşatıyor. Dikkat: ortalamanın
    uzunluğu 1'in altına düşüyor, tekrar normalize etmezsek bütün skorlar sessizce küçülür.
    """
    mean = np.mean(embeddings, axis=0)
    return (mean / np.linalg.norm(mean)).astype(np.float32)


def build_reference(images: list[np.ndarray]) -> tuple[np.ndarray, int]:
    """Yüklenen fotoğraflardan kişinin yüz vektörünü çıkarır.

    Her fotoğrafta en büyük yüzü alıyoruz, çünkü arkada başka biri de olabilir.
    (yüz vektörü, yüz bulunan fotoğraf sayısı) döner.
    """
    embeddings = []
    for image in images:
        faces = detect_faces(image)
        if faces:
            embeddings.append(max(faces, key=lambda f: f.size).embedding)
    if not embeddings:
        raise ValueError("Yüklediğin fotoğraflarda yüz bulunamadı. Yüzünün net ve tam göründüğü, "
                         "çok karanlık olmayan bir fotoğraf dene.")
    return average_embedding(embeddings), len(embeddings)


if __name__ == "__main__":
    # Hızlı deneme için: python -m photo_finder.faces data/races/<yarış> [data/reference]
    from photo_finder.images import list_images, load_image

    race_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else config.RACES_DIR
    ref_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else config.REFERENCE_DIR

    reference, _ = build_reference([load_image(p) for p in list_images(ref_dir)])
    for path in list_images(race_dir):
        faces = detect_faces(load_image(path))
        if not faces:
            print(f"{path.name}: yüz yok")
            continue
        scores = cosine_similarity(reference, np.stack([f.embedding for f in faces]))
        best = float(scores.max())
        mark = "  <-- SEN" if best >= config.FACE_SIMILARITY_THRESHOLD else ""
        print(f"{path.name}: {len(faces)} yüz, en yüksek benzerlik {best:.2f}{mark}")
