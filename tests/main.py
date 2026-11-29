"""
ScentMatch AI
Programme principal

Ce fichier permet de lancer le système de recommandation
de parfums depuis le terminal.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.utils import (
    load_perfumes,
    search_perfumes,
    validate_version,
    validate_positive_int
)


# ==========================================
# CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parent

DATA_PATH = ROOT_DIR / "data" / "nettoyees" / "perfumes_nettoyes.csv"

EMBEDDINGS_PATH = ROOT_DIR / "models" / "embeddings.npy"


# ==========================================
# 1. CHARGEMENT DU MOTEUR
# ==========================================

def load_recommender():
    """
    Charge le moteur de recommandation.
    """

    try:
        from src.recommender import recommend

        return recommend

    except ImportError as error:
        raise ImportError(
            "Le moteur de recommandation est indisponible. "
            "Vérifiez le fichier src/recommender.py."
        ) from error


# ==========================================
# 2. INITIALISATION DES MATRICES
# ==========================================

def initialize_algorithm(df, version):
    """
    Initialise les ressources nécessaires
    selon la version choisie.
    """

    tfidf_matrix = None
    embeddings = None

    if version == 4:

        try:
            from src.vectorization import vectorize_tfidf

            _, tfidf_matrix = vectorize_tfidf(df)

        except ImportError as error:
            raise ImportError(
                "Impossible de charger vectorize_tfidf "
                "depuis src/vectorization.py."
            ) from error

    elif version == 5:

        try:
            from src.vectorization import load_embeddings

            if not EMBEDDINGS_PATH.exists():
                raise FileNotFoundError(
                    f"Embeddings introuvables : {EMBEDDINGS_PATH}"
                )

            embeddings = load_embeddings(EMBEDDINGS_PATH)

            if len(df) != embeddings.shape[0]:
                raise ValueError(
                    "Le nombre de lignes du dataset "
                    "ne correspond pas au nombre d'embeddings."
                )

        except ImportError as error:
            raise ImportError(
                "Impossible de charger load_embeddings "
                "depuis src/vectorization.py."
            ) from error

    return tfidf_matrix, embeddings


# ==========================================
# 3. RECHERCHE DU PARFUM
# ==========================================

def select_perfume(df, query=None):
    """
    Recherche un parfum et permet à l'utilisateur
    de sélectionner précisément un résultat.
    """

    if query is None:

        query = input(
            "\nEntrez le nom du parfum recherché : "
        ).strip()

    results = search_perfumes(df, query)

    if results.empty:
        raise ValueError(
            f"Aucun parfum trouvé pour : {query}"
        )

    print("\n--- Parfums trouvés ---\n")

    results = results.reset_index()

    for position, row in results.iterrows():

        print(
            f"{position + 1}. "
            f"{row.get('perfume', 'Inconnu')} "
            f"- {row.get('brand', 'Marque inconnue')}"
        )

    while True:

        try:

            choice = input(
                "\nSélectionnez le numéro du parfum : "
            )

            choice = validate_positive_int(
                choice,
                "Le numéro du parfum"
            )

            if choice > len(results):
                print("Numéro invalide. Réessayez.")
                continue

            selected = results.iloc[choice - 1]

            return selected["perfume"]

        except ValueError as error:
            print(error)


# ==========================================
# 4. CHOIX DE L'ALGORITHME
# ==========================================

def select_version(version=None):
    """
    Permet de sélectionner une version
    du système de recommandation.
    """

    print("\n--- Algorithmes disponibles ---")

    print("V1 : Recommandation par accords communs")
    print("V2 : Similarité de Jaccard")
    print("V3 : Score combiné")
    print("V4 : Similarité TF-IDF")
    print("V5 : Embeddings et intelligence artificielle")

    if version is None:

        version = input(
            "\nChoisissez une version (1 à 5) : "
        )

    return validate_version(version)


# ==========================================
# 5. EXECUTION DE LA RECOMMANDATION
# ==========================================

def run_recommendation(
    df,
    perfume,
    version,
    number=5,
    min_votes=100
):
    """
    Exécute l'algorithme de recommandation choisi.
    """

    recommend = load_recommender()

    tfidf_matrix, embeddings = initialize_algorithm(
        df,
        version
    )

    print("\nCalcul des recommandations en cours...")

    results = recommend(
        df=df,
        titre=perfume,
        version=version,
        nombre=number,
        min_votes=min_votes,
        tfidf_matrix=tfidf_matrix,
        embeddings=embeddings
    )

    return results


# ==========================================
# 6. AFFICHAGE DES RESULTATS
# ==========================================

def display_results(results, version):
    """
    Affiche les recommandations dans le terminal.
    """

    if results is None or results.empty:

        print("\nAucune recommandation trouvée.")

        return

    score_columns = {
        1: "rating",
        2: "jaccard_score",
        3: "final_score",
        4: "cosine_score",
        5: "semantic_score"
    }

    score_column = score_columns[version]

    print("\n" + "=" * 65)
    print("             RESULTATS SCENTMATCH AI")
    print("=" * 65)

    columns = [
        column for column in [
            "perfume",
            "brand",
            "rating",
            "rating_count",
            score_column
        ]
        if column in results.columns
    ]

    print(
        results[columns].to_string(index=False)
    )

    print("\n" + "=" * 65)

    print(
        f"{len(results)} recommandation(s) affichée(s)."
    )


# ==========================================
# 7. PROGRAMME PRINCIPAL
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="ScentMatch AI - Recommandation de parfums"
    )

    parser.add_argument(
        "--perfume",
        type=str,
        help="Nom du parfum recherché"
    )

    parser.add_argument(
        "--version",
        type=int,
        choices=[1, 2, 3, 4, 5],
        help="Version de l'algorithme"
    )

    parser.add_argument(
        "--number",
        type=int,
        default=5,
        help="Nombre de recommandations"
    )

    parser.add_argument(
        "--min-votes",
        type=int,
        default=100,
        help="Nombre minimum d'avis"
    )

    args = parser.parse_args()

    print("\n" + "=" * 55)
    print("              BIENVENUE SUR SCENTMATCH AI")
    print("         Votre assistant de recommandation")
    print("=" * 55)

    try:

        # Chargement des données
        print("\nChargement de la base de données...")

        df = load_perfumes(DATA_PATH)

        print(
            f"{len(df)} parfums chargés avec succès."
        )

        # Recherche du parfum
        perfume = select_perfume(
            df,
            args.perfume
        )

        # Choix de la version
        version = select_version(
            args.version
        )

        # Validation des paramètres
        number = validate_positive_int(
            args.number,
            "Le nombre de recommandations"
        )

        min_votes = validate_positive_int(
            args.min_votes,
            "Le nombre minimum d'avis"
        )

        # Exécution
        results = run_recommendation(
            df=df,
            perfume=perfume,
            version=version,
            number=number,
            min_votes=min_votes
        )

        # Affichage
        display_results(
            results,
            version
        )

    except (ValueError, FileNotFoundError, ImportError) as error:

        print(f"\nERREUR : {error}")

        sys.exit(1)

    except Exception as error:

        print(
            f"\nUne erreur inattendue est survenue : {error}"
        )

        sys.exit(1)


# ==========================================
# POINT D'ENTREE
# ==========================================

if __name__ == "__main__":
    main()