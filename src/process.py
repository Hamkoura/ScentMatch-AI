print("Démarrage du programme")
import pandas as pd
from pathlib import Path

def load_data(path):
    df = pd.read_csv(
        path,
        sep=";",
        decimal=",",
        encoding="latin-1"
    )

    return df

def clean_data(df):
    df = df.copy()

    # Supprimer les colonnes inutiles
    df = df.drop(columns=[
        "Country",
        "Perfumer1",
        "Perfumer2"
    ])

    # Renommer les colonnes
    df = df.rename(columns={
        "Perfume": "perfume",
        "Brand": "brand",
        "Gender": "gender",
        "Rating Value": "rating",
        "Rating Count": "rating_count",
        "Year": "year",
        "Top": "top_notes",
        "Middle": "middle_notes",
        "Base": "base_notes"
    })

    # Supprimer les doublons
    df = df.drop_duplicates()

    # Supprimer les parfums non identifiables
    df = df.dropna(subset=["perfume", "brand"])

    # Traiter les genres manquants
    df["gender"] = df["gender"].fillna("unknown")

    return df

def normalize_data(df):
    """Normalise les notes et les accords olfactifs."""

    colonnes_olfactives = [
        "top_notes",
        "middle_notes",
        "base_notes",
        "mainaccord1",
        "mainaccord2",
        "mainaccord3",
        "mainaccord4",
        "mainaccord5"
    ]

    for colonne in colonnes_olfactives:

        df[colonne] = (
            df[colonne]
            .fillna("")
            .astype(str)
            .str.lower()
            .str.strip()
        )

    return df

def create_features(df):
    """Construit les caractéristiques olfactives."""

    colonnes_accords = [
        "mainaccord1",
        "mainaccord2",
        "mainaccord3",
        "mainaccord4",
        "mainaccord5"
    ]

    # Regrouper les accords
    df["accords"] = df[colonnes_accords].apply(
        lambda ligne: ", ".join(
            valeur for valeur in ligne if valeur
        ),
        axis=1
    )

    # Construire le profil olfactif complet
    colonnes_profil = [
        "top_notes",
        "middle_notes",
        "base_notes",
        "accords"
    ]

    df["olfactory_profile"] = df[colonnes_profil].apply(
        lambda ligne: ", ".join(
            valeur for valeur in ligne if valeur
        ),
        axis=1
    )

    return df

def export_data(df, path):
    """Exporte le dataset nettoyé."""

    Path(path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        path,
        sep=";",
        decimal=".",
        encoding="utf-8",
        index=False
    )

    print("Dataset exporté avec succès.")

def preprocess(input_path, output_path):
    """Exécute le pipeline de préparation des données."""

    df = load_data(input_path)

    print("Dimensions initiales :", df.shape)

    df = clean_data(df)
    df = normalize_data(df)
    df = create_features(df)

    print("Dimensions finales :", df.shape)

    export_data(df, output_path)

    return df

if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parent.parent

    input_path = ROOT / "data/raw/fra_cleaned.csv"
    output_path = ROOT / "data/nettoyees/perfumes_nettoyes.csv"

    preprocess(input_path, output_path)