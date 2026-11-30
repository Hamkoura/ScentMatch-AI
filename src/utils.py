from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def load_perfumes(csv_path=None):
    """Charge le fichier perfumes_nettoyes.csv."""
    path = Path(csv_path) if csv_path else ROOT / "data/nettoyees/perfumes_nettoyes.csv"
    return pd.read_csv(path, sep=";", decimal=".", encoding="utf-8")


def load_embeddings(embeddings_path=None, expected_rows=None):
    """Charge embeddings.npy et vérifie le nombre de lignes si demandé."""
    path = Path(embeddings_path) if embeddings_path else ROOT / "models/embeddings.npy"
    embeddings = np.load(path)
    if expected_rows is not None and embeddings.shape[0] != expected_rows:
        raise ValueError(
            f"Nombre d'embeddings ({embeddings.shape[0]}) != lignes du CSV ({expected_rows})"
        )
    return embeddings


def format_results(df_res, extra_cols=None):
    """Retourne les colonnes principales d'un résultat de recommandation."""
    cols = ["perfume", "brand", "rating", "rating_count"]
    if extra_cols:
        cols.extend(col for col in extra_cols if col in df_res.columns)
    cols = [col for col in cols if col in df_res.columns]
    return df_res[cols].copy()