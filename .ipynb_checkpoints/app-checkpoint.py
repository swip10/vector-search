\
import os, io, time, glob, json, math, pathlib, csv
from typing import List, Dict, Tuple

import numpy as np
from PIL import Image

import streamlit as st
from sentence_transformers import SentenceTransformer
import faiss

# ---------- Config ----------
st.set_page_config(page_title="Recherche d'images vectorielle", layout="wide")
CACHE_DIR = "cache"
os.makedirs(CACHE_DIR, exist_ok=True)

DEFAULT_MODEL = "clip-ViT-B-32"
BATCH_SIZE = 32

# ---------- Helpers ----------
@st.cache_resource(show_spinner=False)
def load_model(model_name: str = DEFAULT_MODEL):
    return SentenceTransformer(model_name)

def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / norms

def build_faiss_index(vectors: np.ndarray, metric: str = "cosine"):
    d = vectors.shape[1]
    if metric == "cosine":
        # cosine ~ dot-product on normalized vectors
        index = faiss.IndexFlatIP(d)
    else:
        index = faiss.IndexFlatL2(d)
    index.add(vectors)
    return index

def save_cache_old(meta: List[Dict], vectors: np.ndarray, index: faiss.Index, cache_dir: str = CACHE_DIR):
    os.makedirs(cache_dir, exist_ok=True)
    with open(os.path.join(cache_dir, "images_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    np.save(os.path.join(cache_dir, "vectors.npy"), vectors)
    faiss.write_index(index, os.path.join(cache_dir, "index.faiss"))

def save_cache(meta: List[Dict], vectors: np.ndarray, index: faiss.Index, cache_dir: str = CACHE_DIR):
    os.makedirs(cache_dir, exist_ok=True)

    # On enlève les champs non sérialisables (ex: preview en bytes)
    meta_json = []
    for m in meta:
        m2 = dict(m)               # copie
        m2.pop("preview", None)    # on supprime le champ preview s'il existe
        meta_json.append(m2)

    with open(os.path.join(cache_dir, "images_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_json, f, ensure_ascii=False, indent=2)

    np.save(os.path.join(cache_dir, "vectors.npy"), vectors)
    faiss.write_index(index, os.path.join(cache_dir, "index.faiss"))


def load_cache(cache_dir: str = CACHE_DIR):
    meta_path = os.path.join(cache_dir, "images_meta.json")
    vec_path = os.path.join(cache_dir, "vectors.npy")
    index_path = os.path.join(cache_dir, "index.faiss")
    if not (os.path.exists(meta_path) and os.path.exists(vec_path) and os.path.exists(index_path)):
        return None, None, None
    metas = json.load(open(meta_path, "r", encoding="utf-8"))
    vectors = np.load(vec_path)
    index = faiss.read_index(index_path)
    return metas, vectors, index

def open_image(file_or_path):
    if isinstance(file_or_path, (str, os.PathLike)):
        return Image.open(file_or_path).convert("RGB")
    else:
        return Image.open(io.BytesIO(file_or_path.read())).convert("RGB")

def ensure_preview(meta_item: Dict, max_size=(512, 512)):
    # Create a small preview array to display without re-reading from disk
    path = meta_item["path"]
    if os.path.exists(path):
        img = Image.open(path).convert("RGB")
    else:
        # Uploaded bytes embedded in meta (legacy support; not used now)
        if "bytes" in meta_item:
            img = Image.open(io.BytesIO(bytes(meta_item["bytes"]))).convert("RGB")
        else:
            # Fallback: create a blank image
            img = Image.new("RGB", max_size, (200, 200, 200))
    img.thumbnail(max_size)
    bio = io.BytesIO()
    img.save(bio, format="JPEG", quality=85)
    meta_item["preview"] = bio.getvalue()
    return meta_item

def encode_images(model, pil_images: List[Image.Image]) -> np.ndarray:
    emb = model.encode(pil_images, batch_size=BATCH_SIZE, convert_to_numpy=True, normalize_embeddings=True)
    return emb.astype("float32")

def encode_text(model, texts: List[str]) -> np.ndarray:
    emb = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return emb.astype("float32")

def search_index(index, query_vec: np.ndarray, metas: List[Dict], k=10, metric="cosine"):
    if metric == "cosine":
        # Index is IP; higher is better.
        sims, ids = index.search(query_vec, k)
        results = [(float(sims[0][i]), metas[int(ids[0][i])]) for i in range(len(ids[0]))]
    else:
        dists, ids = index.search(query_vec, k)
        results = [(float(-dists[0][i]), metas[int(ids[0][i])]) for i in range(len(ids[0]))]
    # Ensure previews
    for _, m in results:
        ensure_preview(m)
    return results

def scan_local_folder(folder: str):
    all_paths = []
    for ext in ("*.jpg","*.jpeg","*.png","*.webp"):
        all_paths.extend(glob.glob(os.path.join(folder, "**", ext), recursive=True))
    metas, imgs = [], []
    for p in sorted(all_paths):
        label = pathlib.Path(p).parent.name
        metas.append({"path": p, "label": label})
        imgs.append(Image.open(p).convert("RGB"))
    return metas, imgs

def display_results(results: List[Tuple[float, Dict]], title: str):
    st.subheader(title)
    cols = st.columns(5)
    for i, (score, meta) in enumerate(results):
        with cols[i % 5]:
            st.caption(f"score={score:.4f}")
            st.image(meta["preview"], use_column_width=True, caption=meta.get("label",""))

def results_to_csv_bytes(results: List[Tuple[float, Dict]]):
    # Convert results to CSV in-memory
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["rank", "score", "label", "path"])
    for rank, (score, meta) in enumerate(results, start=1):
        writer.writerow([rank, f"{score:.6f}", meta.get("label",""), meta.get("path","")])
    return output.getvalue().encode("utf-8")

def synthesize_answer(question: str, hits: List[Tuple[float, Dict]], max_refs: int = 5) -> str:
    # Naive synthesis from metadata (no LLM): list the most relevant labels/paths
    if not hits:
        return "Aucun résultat pertinent trouvé avec l'index courant."
    refs = hits[:max_refs]
    labels = [m.get("label","") for _, m in refs]
    paths = [m.get("path","") for _, m in refs]
    uniq_labels = {}
    for lab in labels:
        if lab:
            uniq_labels[lab] = uniq_labels.get(lab, 0) + 1
    parts = [f"Question: {question}",
             "Réponse (synthèse heuristique) :",
             "- Thèmes probables (par fréquence) : " + ", ".join(f"{k} (x{v})" for k, v in sorted(uniq_labels.items(), key=lambda x: -x[1])) if uniq_labels else "- (aucun thème déduit)",
             "- Exemples d'images pertinentes :"] + [f"  • {p}" for p in paths]
    return "\n".join(parts)

# ---------- UI ----------
st.title("Recherche d'images par similarité (Vector Search)")

with st.sidebar:
    st.header("Paramètres")
    model_name = st.text_input("Modèle SentenceTransformer", value=DEFAULT_MODEL, help="Ex: clip-ViT-B-32")
    metric = st.selectbox("Métrique", ["cosine", "L2"], index=0)
    topk = st.slider("Top-K", min_value=1, max_value=50, value=9)
    st.markdown("---")
    st.caption("Cache: `cache/` (métadonnées, vecteurs, index)")

model = load_model(model_name)

tabs = st.tabs(["Indexation", "Recherche", "RAG (texte + image)", "Doublons", "Clustering"])

# ---- Tab: Indexation ----
with tabs[0]:
    st.subheader("1) Construire l'index")
    col_up, col_folder = st.columns(2)
    metas, vectors, index = load_cache()
    if metas is not None:
        st.success(f"Cache chargé ({len(metas)} images)")

    with col_up:
        st.markdown("**Téléverser des images**")
        files = st.file_uploader("Glissez-déposez des images ici", type=["jpg","jpeg","png","webp"], accept_multiple_files=True)
        if files and st.button("Indexer les images téléversées"):
            pil_imgs, metas = [], []
            for i, f in enumerate(files):
                try:
                    content = f.read()
                    img = Image.open(io.BytesIO(content)).convert("RGB")
                    pil_imgs.append(img)
                    metas.append({"path": f.name, "label": "uploaded"})
                except Exception as e:
                    st.warning(f"Impossible de lire {f.name}: {e}")
            with st.spinner("Encodage des embeddings…"):
                vectors = encode_images(model, pil_imgs)
            index = build_faiss_index(vectors, metric)
            # previews
            for m, img in zip(metas, pil_imgs):
                bio = io.BytesIO()
                img.thumbnail((512,512))
                img.save(bio, format="JPEG", quality=85)
                m["preview"] = bio.getvalue()
            save_cache(metas, vectors, index)
            st.success(f"Index construit avec {len(metas)} images ✓")

    with col_folder:
        st.markdown("**Scanner un dossier local** (ex: `./data`)")
        folder = st.text_input("Chemin du dossier")
        if st.button("Indexer le dossier") and folder:
            with st.spinner("Lecture des images…"):
                metas, pil_imgs = scan_local_folder(folder)
            if len(metas) == 0:
                st.error("Aucune image trouvée.")
            else:
                with st.spinner("Encodage des embeddings…"):
                    vectors = encode_images(model, pil_imgs)
                index = build_faiss_index(vectors, metric)
                for m in metas:
                    ensure_preview(m)
                save_cache(metas, vectors, index)
                st.success(f"Index construit avec {len(metas)} images ✓")

# ---- Tab: Recherche ----
with tabs[1]:
    st.subheader("2) Rechercher")
    metas, vectors, index = load_cache()
    if index is None:
        st.info("Aucun index disponible. Veuillez d'abord construire l'index dans l'onglet *Indexation*.")
    else:
        c1, c2 = st.columns(2)
        # session to store last results for CSV export
        if "last_results" not in st.session_state:
            st.session_state["last_results"] = []

        with c1:
            st.markdown("**Texte → Image**")
            query_text = st.text_input("Votre requête texte", value="a cute cat on a sofa")
            if st.button("Rechercher (texte)"):
                q = encode_text(model, [query_text])
                results = search_index(index, q, metas, k=topk, metric=metric)
                st.session_state["last_results"] = results
                # display
                cols = st.columns(5)
                for i, (score, meta) in enumerate(results):
                    with cols[i % 5]:
                        st.caption(f"score={score:.4f}")
                        st.image(meta["preview"], use_column_width=True, caption=meta.get("label",""))
                # CSV export
                csv_bytes = "\\n".join(["rank,score,label,path"] + [f"{i+1},{results[i][0]:.6f},{results[i][1].get('label','')},{results[i][1].get('path','')}" for i in range(len(results))]).encode("utf-8")
                st.download_button("⬇️ Exporter résultats (CSV)", data=csv_bytes, file_name="results_text_query.csv", mime="text/csv")

        with c2:
            st.markdown("**Image → Image**")
            qimg_file = st.file_uploader("Téléverser une image requête", type=["jpg","jpeg","png","webp"], key="qimg")
            if st.button("Rechercher (image)") and qimg_file is not None:
                qimg = open_image(qimg_file)
                st.image(qimg, caption="Image requête", use_column_width=False, width=256)
                q = encode_images(model, [qimg])
                results = search_index(index, q, metas, k=topk, metric=metric)
                st.session_state["last_results"] = results
                cols = st.columns(5)
                for i, (score, meta) in enumerate(results):
                    with cols[i % 5]:
                        st.caption(f"score={score:.4f}")
                        st.image(meta["preview"], use_column_width=True, caption=meta.get("label",""))
                csv_bytes = "\\n".join(["rank,score,label,path"] + [f"{i+1},{results[i][0]:.6f},{results[i][1].get('label','')},{results[i][1].get('path','')}" for i in range(len(results))]).encode("utf-8")
                st.download_button("⬇️ Exporter résultats (CSV)", data=csv_bytes, file_name="results_image_query.csv", mime="text/csv")

# ---- Tab: RAG (texte + image) ----
with tabs[2]:
    st.subheader("3) RAG (texte + image) — récupération + synthèse légère")
    metas, vectors, index = load_cache()
    if index is None:
        st.info("Aucun index disponible.")
    else:
        qcol1, qcol2 = st.columns(2)
        with qcol1:
            question = st.text_input("Question / besoin (texte)", value="Trouver des images de chats sur un canapé")
        with qcol2:
            qimg_file = st.file_uploader("Optionnel : image requête", type=["jpg","jpeg","png","webp"], key="rag_img")

        if st.button("Lancer la recherche RAG"):
            queries = []
            if question.strip():
                queries.append(question.strip())
            # Encode text
            vecs = None
            if queries:
                vecs = encode_text(model, queries)
            # If image is provided, encode and combine (moyenne)
            if qimg_file is not None:
                qimg = open_image(qimg_file)
                st.image(qimg, caption="Image requête (optionnelle)", width=256)
                img_vec = encode_images(model, [qimg])
                vecs = img_vec if vecs is None else (vecs + img_vec) / 2.0
            if vecs is None:
                st.warning("Veuillez fournir un texte ou une image.")
            else:
                results = search_index(index, vecs, metas, k=topk, metric=metric)
                # Display results
                st.markdown("**Résultats RAG (top-K)**")
                cols = st.columns(5)
                for i, (score, meta) in enumerate(results):
                    with cols[i % 5]:
                        st.caption(f"score={score:.4f}")
                        st.image(meta["preview"], use_column_width=True, caption=meta.get("label",""))
                # Synthesis
                answer = synthesize_answer(question, results, max_refs=5)
                st.markdown("**Réponse synthétisée (heuristique)**")
                st.code(answer, language="markdown")

                # CSV export
                csv_bytes = "\\n".join(["rank,score,label,path"] + [f"{i+1},{results[i][0]:.6f},{results[i][1].get('label','')},{results[i][1].get('path','')}" for i in range(len(results))]).encode("utf-8")
                st.download_button("⬇️ Exporter résultats (CSV)", data=csv_bytes, file_name="results_rag.csv", mime="text/csv")

# ---- Tab: Doublons ----
with tabs[3]:
    st.subheader("4) Détection de doublons / quasi-doublons")
    metas, vectors, index = load_cache()
    if vectors is None:
        st.info("Aucun index disponible.")
    else:
        k = st.slider("Voisins considérés", 2, 10, 2)
        thr = st.slider("Seuil de similarité (cosine ~1)", 0.80, 0.999, 0.95)
        if st.button("Détecter"):
            sims, ids = index.search(vectors, k)
            pairs = []
            for i in range(len(vectors)):
                j = int(ids[i][1])  # plus proche voisin hors soi
                s = float(sims[i][1])
                if s >= thr and i < j:
                    pairs.append((i, j, s))
            st.write(f"Pairs détectées: {len(pairs)}")
            for i, j, s in pairs[:50]:
                c = st.columns(2)
                with c[0]:
                    ensure_preview(metas[i])
                    st.image(metas[i]["preview"], caption=f"#{i}  score={s:.4f}")
                with c[1]:
                    ensure_preview(metas[j])
                    st.image(metas[j]["preview"], caption=f"#{j}  score={s:.4f}")

# ---- Tab: Clustering ----
with tabs[4]:
    st.subheader("5) Clustering (KMeans)")
    metas, vectors, index = load_cache()
    if vectors is None:
        st.info("Aucun index disponible.")
    else:
        from sklearn.cluster import KMeans
        k = st.slider("Nombre de clusters", 2, 20, 5)
        if st.button("Lancer KMeans"):
            with st.spinner("Clustering…"):
                km = KMeans(n_clusters=k, random_state=42, n_init="auto")
                labels = km.fit_predict(vectors)
            st.success("Terminé ✓")
            # Affichage par cluster
            for c in range(k):
                st.markdown(f"### Cluster {c}")
                idxs = [i for i, lab in enumerate(labels) if lab == c]
                cols = st.columns(5)
                for idx, i in enumerate(idxs[:25]):
                    ensure_preview(metas[i])
                    with cols[idx % 5]:
                        st.image(metas[i]["preview"], use_column_width=True, caption=metas[i].get("label",""))
