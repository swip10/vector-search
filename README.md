# Streamlit — Recherche d'images par similarité (Vector Search)

Cette app Streamlit illustre un cas pratique complet :
- Extraction d'**embeddings** d'images (modèle **CLIP ViT-B/32** via `sentence-transformers`).
- Construction d'un **index vectoriel** avec **FAISS** (cosine).
- Recherche **texte → image** et **image → image**.
- **Détection de doublons** et **clustering** (KMeans).
- Dataset : soit **téléversement** d'images, soit **scan d’un dossier local**.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate  # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
```

> Optionnel: pour CPU uniquement, `torch` peut prendre du temps à s'installer. Vous pouvez aussi utiliser un environnement conda.

## Lancement

```bash
streamlit run app.py
```

## Utilisation
1. Onglet **Indexation** : téléversez un lot d'images **ou** indiquez un dossier local à scanner (ex: `./data`).  
   - Les embeddings sont calculés et mis en cache (`cache/images_meta.json`, `cache/vectors.npy`, `cache/index.faiss`).  
2. Onglet **Recherche** : saisissez une requête **texte** ou téléversez une **image requête**.  
3. Onglet **Doublons** : détecte les quasi-doublons.  
4. Onglet **Clustering** : regroupe les images par thèmes (KMeans).

## Notes
- Modèle par défaut : `clip-ViT-B-32`.
- Similarité: **cosine** (produit scalaire sur vecteurs normalisés).
