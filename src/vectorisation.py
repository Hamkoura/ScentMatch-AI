import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer

def tokenize_profile(texte):


    return [
        note.strip()
        for note in texte.split(",")
        if note.strip()
    ]
"Sépare les caractéristiques olfactives."

def vectorize_tfidf(df):


    vectorizer = TfidfVectorizer(
        tokenizer=tokenize_profile,
        token_pattern=None
    )

    tfidf_matrix = vectorizer.fit_transform(
        df["olfactory_profile"].fillna("")
    )

    return vectorizer, tfidf_matrix
"Vectorise les profils olfactifs avec TF-IDF."

def load_model():
    """Charge le modèle IA préentraîné."""

    model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    return model

def generate_embeddings(df, model):
    """Génère les embeddings des profils olfactifs."""

    profils = df["olfactory_profile"].fillna("").tolist()

    embeddings = model.encode(
        profils,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    return embeddings

def save_embeddings(embeddings, path):
    """Sauvegarde les embeddings dans un fichier .npy."""

    Path(path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(path, embeddings)

    print("Embeddings sauvegardés avec succès.")

def load_embeddings(path):
    """Charge les embeddings déjà sauvegardés."""

    return np.load(path)


def encode_query(query, model):
    """Vectorise la recherche de l'utilisateur."""

    vecteur_recherche = model.encode(
        [query],
        normalize_embeddings=True
    )

    return vecteur_recherche

def vectorization_pipeline(df, output_path):
    """Exécute le pipeline de vectorisation IA."""

    model = load_model()

    embeddings = generate_embeddings(df, model)

    save_embeddings(embeddings, output_path)

    return embeddings

if __name__ == "__main__":

    ROOT = Path(__file__).resolve().parent.parent

    data_path = ROOT / "data/nettoyees/perfumes_nettoyes.csv"

    output_path = ROOT / "models/embeddings.npy"

    df = pd.read_csv(
        data_path,
        sep=";",
        decimal=".",
        encoding="utf-8"
    )

    if output_path.exists():

        embeddings = load_embeddings(output_path)

        print("Embeddings existants chargés.")

    else:

        embeddings = vectorization_pipeline(
            df, output_path
        )

    print("Dimensions :", embeddings.shape)