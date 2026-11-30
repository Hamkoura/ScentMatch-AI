import numpy as np
import pandas as pd
import pytest

from src.recommender import (
    extraire_accords,
    find_perfume,
    jaccard_similarity,
    recommend,
)
from src.vectorisation import vectorize_tfidf

DF_TEST = pd.DataFrame(
    [
        {
            "perfume": "parfum-a",
            "brand": "marque-a",
            "rating": 4.2,
            "rating_count": 200,
            "accords": "woody, amber",
            "olfactory_profile": "woody, amber, vanilla",
        },
        {
            "perfume": "parfum-b",
            "brand": "marque-b",
            "rating": 4.5,
            "rating_count": 300,
            "accords": "woody, amber",
            "olfactory_profile": "woody, amber, musk",
        },
        {
            "perfume": "parfum-c",
            "brand": "marque-c",
            "rating": 3.9,
            "rating_count": 150,
            "accords": "citrus, fresh",
            "olfactory_profile": "citrus, fresh, lemon",
        },
    ]
)

EMB_TEST = np.array(
    [
        [1.0, 0.0],
        [0.9, 0.1],
        [0.0, 1.0],
    ],
    dtype=np.float32,
)


def test_fonctions_base():
    assert extraire_accords("woody, amber, woody") == {"woody", "amber"}
    assert extraire_accords(None) == set()
    assert jaccard_similarity({"woody", "amber"}, {"woody", "amber"}) == 1.0
    assert find_perfume(DF_TEST, "parfum-a") == 0


def test_find_perfume_erreur():
    with pytest.raises(ValueError):
        find_perfume(DF_TEST, "introuvable")


def test_recommend_v1_a_v5():
    _, tfidf_matrix = vectorize_tfidf(DF_TEST)

    for version in [1, 2, 3]:
        res = recommend(DF_TEST, "parfum-a", version=version, nombre=2, min_votes=100)
        assert not res.empty
        assert "parfum-a" not in res["perfume"].values

    res_v4 = recommend(
        DF_TEST, "parfum-a", version=4, nombre=2, min_votes=100, tfidf_matrix=tfidf_matrix
    )
    assert not res_v4.empty

    res_v5 = recommend(
        DF_TEST, "parfum-a", version=5, nombre=2, min_votes=100, embeddings=EMB_TEST
    )
    assert not res_v5.empty


def test_recommend_erreurs_parametres():
    with pytest.raises(ValueError):
        recommend(DF_TEST, "parfum-a", version=4, tfidf_matrix=None)

    with pytest.raises(ValueError):
        recommend(DF_TEST, "parfum-a", version=5, embeddings=None)

    with pytest.raises(ValueError):
        recommend(DF_TEST, "parfum-a", version=99)