import pandas as pd
import numpy as np

from sklearn.metrics.pairwise import cosine_similarity
from src.vectorisation import encode_query

def extraire_accords(texte):
    """Transforme les accords en ensemble Python."""

    if pd.isna(texte):
        return set()

    return {
        accord.strip().lower()
        for accord in texte.split(",")
        if accord.strip()
    }

def find_perfume(df, titre):
    """Recherche un parfum dans le dataset."""

    resultats = df[
        df["perfume"].str.contains(
            titre,
            case=False,
            na=False,
            regex=False
        )
    ]

    if resultats.empty:
        raise ValueError("Parfum introuvable")

    return resultats.iloc[0].name

def jaccard_similarity(a, b):
    """Calcule la similarité entre deux ensembles."""

    intersection = len(a & b)
    union = len(a | b)

    if union == 0:
        return 0

    return intersection / union

def filter_propositions(df, index_reference=None, min_votes=100):
    """Filtre les parfums pouvant être recommandés."""

    propositions = df[
        (df["rating_count"] >= min_votes) &
        (
            df["olfactory_profile"]
            .fillna("")
            .str.replace(",", "", regex=False)
            .str.strip() != ""
        )
    ].copy()

    if index_reference is not None:
        propositions = propositions[
            propositions.index != index_reference
        ]

    return propositions

# V1 : RECOMMANDATION CLASSIQUE

def recommend_v1(df, titre, nombre=5, min_votes=100):
    """Recommande selon les accords communs et la note."""

    df = df.copy()

    index_reference = find_perfume(df, titre)

    df["accords_set"] = df["accords"].apply(
        extraire_accords
    )

    accords_reference = df.loc[
        index_reference, "accords_set"
    ]

    df["accords_communs"] = df["accords_set"].apply(
        lambda accords: len(accords & accords_reference)
    )

    propositions = filter_propositions(
        df, index_reference, min_votes
    )

    propositions = propositions[
        propositions["accords_communs"] > 0
    ]

    return propositions.sort_values(
        by="rating",
        ascending=False
    ).head(nombre)

# V2 : RECOMMANDATION AVEC SIMILARITE DE JACCARD

def recommend_v2(df, titre, nombre=5, min_votes=100):
    """Recommande selon la similarité de Jaccard."""

    df = df.copy()

    index_reference = find_perfume(df, titre)

    df["accords_set"] = df["accords"].apply(
        extraire_accords
    )

    accords_reference = df.loc[
        index_reference, "accords_set"
    ]

    df["jaccard_score"] = df["accords_set"].apply(
        lambda accords: jaccard_similarity(
            accords, accords_reference
        )
    )

    propositions = filter_propositions(
        df, index_reference, min_votes
    )

    propositions = propositions[
        propositions["jaccard_score"] > 0
    ]

    return propositions.sort_values(
        by=["jaccard_score", "rating"],
        ascending=False
    ).head(nombre)

#V3 : RECOMMANDATION AVEC PONDERATION
def recommend_v3(df, titre, nombre=5, min_votes=100):
    """Combine similarité, note et popularité."""

    df = df.copy()

    index_reference = find_perfume(df, titre)

    df["accords_set"] = df["accords"].apply(
        extraire_accords
    )

    accords_reference = df.loc[
        index_reference, "accords_set"
    ]

    df["jaccard_score"] = df["accords_set"].apply(
        lambda accords: jaccard_similarity(
            accords, accords_reference
        )
    )

    df["rating_normalized"] = df["rating"] / 5

    max_votes = df["rating_count"].max()

    if max_votes > 0:
        df["popularity_normalized"] = (
            np.log1p(df["rating_count"]) /
            np.log1p(max_votes)
        )
    else:
        df["popularity_normalized"] = 0

    df["final_score"] = (
        0.7 * df["jaccard_score"] +
        0.2 * df["rating_normalized"] +
        0.1 * df["popularity_normalized"]
    )

    propositions = filter_propositions(
        df, index_reference, min_votes
    )

    propositions = propositions[
        propositions["jaccard_score"] > 0
    ]

    return propositions.sort_values(
        by="final_score",
        ascending=False
    ).head(nombre)

#V4 : RECOMMANDATION AVEC TD-IDF

def recommend_v4(
    df, tfidf_matrix, titre,
    nombre=5, min_votes=100
):
    """Recommande avec TF-IDF et similarité cosinus."""

    df = df.copy()

    index_reference = find_perfume(df, titre)

    position_reference = df.index.get_loc(
        index_reference
    )

    similarites = cosine_similarity(
        tfidf_matrix[position_reference],
        tfidf_matrix
    ).flatten()

    df["cosine_score"] = similarites

    propositions = filter_propositions(
        df, index_reference, min_votes
    )

    propositions = propositions[
        propositions["cosine_score"] > 0
    ]

    return propositions.sort_values(
        by=["cosine_score", "rating"],
        ascending=False
    ).head(nombre)

#V5 :  recommandation avec model I; sentence transformers

def recommend_v5(
    df, embeddings, titre,
    nombre=5, min_votes=100
):
    """Recommande selon la similarité sémantique."""

    df = df.copy()

    index_reference = find_perfume(df, titre)

    position_reference = df.index.get_loc(
        index_reference
    )

    similarites = cosine_similarity(
        embeddings[
            position_reference:position_reference + 1
        ],
        embeddings
    ).flatten()

    df["semantic_score"] = similarites

    propositions = filter_propositions(
        df, index_reference, min_votes
    )

    propositions = propositions[
        propositions["semantic_score"] > 0
    ]

    return propositions.sort_values(
        by=["semantic_score", "rating"],
        ascending=False
    ).head(nombre)


#BONUS: RECHERCHE PAR LANGAGE NATUREL
def recommend_by_query(
    df, embeddings, model, query,
    nombre=5, min_votes=100
):
    """Recommande selon une description utilisateur."""

    df = df.copy()

    vecteur_recherche = encode_query(query, model)

    scores = cosine_similarity(
        vecteur_recherche,
        embeddings
    ).flatten()

    df["query_score"] = scores

    propositions = filter_propositions(
        df, min_votes=min_votes
    )

    return propositions.sort_values(
        by="query_score",
        ascending=False
    ).head(nombre)

#fonction principale de recommandation
def recommend(
    df, titre, version=1, nombre=5,
    min_votes=100,
    tfidf_matrix=None, embeddings=None
):

    if version == 1:
        return recommend_v1(
            df, titre, nombre, min_votes
        )

    elif version == 2:
        return recommend_v2(
            df, titre, nombre, min_votes
        )

    elif version == 3:
        return recommend_v3(
            df, titre, nombre, min_votes
        )

    elif version == 4:
        if tfidf_matrix is None:
            raise ValueError("Matrice TF-IDF manquante")

        return recommend_v4(
            df, tfidf_matrix, titre,
            nombre, min_votes
        )

    elif version == 5:
        if embeddings is None:
            raise ValueError("Embeddings manquants")

        return recommend_v5(
            df, embeddings, titre,
            nombre, min_votes
        )

    else:
        raise ValueError("Version inconnue")


if __name__ == "__main__":

    from pathlib import Path
    from src.vectorisation import (
        load_embeddings,
        vectorize_tfidf
    )

    ROOT = Path(__file__).resolve().parent.parent

    df = pd.read_csv(
        ROOT / "data/nettoyees/perfumes_nettoyes.csv",
        sep=";",
        decimal=".",
        encoding="utf-8"
    )

    vectorizer, tfidf_matrix = vectorize_tfidf(df)

    embeddings = load_embeddings(
        ROOT / "models/embeddings.npy"
    )

    titre = input("Entrez le nom d'un parfum : ")

    for version in range(1, 6):

        print(f"\n--- VERSION {version} ---")

        resultats = recommend(
            df,
            titre,
            version=version,
            nombre=5,
            tfidf_matrix=tfidf_matrix,
            embeddings=embeddings
        )

        print(resultats[
            ["perfume", "brand", "rating"]
        ])