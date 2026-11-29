"""
ScentMatch AI
Application web développée avec Streamlit.

Cette application permet de rechercher des parfums
et d'obtenir des recommandations grâce aux algorithmes V1 à V5.
"""

import streamlit as st
import pandas as pd

from pathlib import Path


# ==================================================
# CONFIGURATION
# ==================================================

ROOT_DIR = Path(__file__).resolve().parent

DATA_PATH = ROOT_DIR / "data" / "nettoyees" / "perfumes_nettoyes.csv"

EMBEDDINGS_PATH = ROOT_DIR / "models" / "embeddings.npy"


st.set_page_config(
    page_title="ScentMatch AI",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# STYLE CSS
# ==================================================

def load_css():

    st.markdown("""
        <style>

        .stApp {
            background-color: #111318;
            color: white;
        }

        h1, h2, h3 {
            color: #E8C6A8;
        }

        .main-title {
            font-size: 45px;
            font-weight: bold;
            color: #E8C6A8;
            text-align: center;
        }

        .subtitle {
            text-align: center;
            color: #B5B5B5;
            font-size: 18px;
            margin-bottom: 30px;
        }

        .perfume-card {
            background-color: #20232B;
            padding: 20px;
            border-radius: 12px;
            border: 1px solid #444;
            margin-bottom: 15px;
        }

        .score {
            color: #E8C6A8;
            font-weight: bold;
        }

        div.stButton > button {
            background-color: #B98B68;
            color: white;
            border-radius: 8px;
            border: none;
            padding: 10px 20px;
        }

        div.stButton > button:hover {
            background-color: #D0A17D;
            color: white;
        }

        </style>
    """, unsafe_allow_html=True)


# ==================================================
# CHARGEMENT DES DONNEES
# ==================================================

@st.cache_data
def load_data():

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Dataset introuvable : {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH,
        sep=";",
        decimal=".",
        encoding="utf-8"
    )

    if df.empty:

        raise ValueError(
            "Le dataset ne contient aucun parfum."
        )

    return df


# ==================================================
# CHARGEMENT DES RESSOURCES IA
# ==================================================

@st.cache_resource
def load_tfidf(df):

    from src.vectorization import vectorize_tfidf

    vectorizer, matrix = vectorize_tfidf(df)

    return vectorizer, matrix


@st.cache_resource
def load_embeddings():

    from src.vectorization import load_embeddings as load_vectors

    if not EMBEDDINGS_PATH.exists():

        raise FileNotFoundError(
            "Les embeddings sont introuvables. "
            "Exécutez d'abord src/vectorization.py."
        )

    return load_vectors(EMBEDDINGS_PATH)


@st.cache_resource
def load_ai_model():

    from src.vectorization import load_model

    return load_model()


# ==================================================
# RECHERCHE DE PARFUMS
# ==================================================

def search_perfumes(df, query):

    if not query:

        return df.iloc[0:0]

    query = query.lower().strip()

    perfume_names = (
        df["perfume"]
        .fillna("")
        .astype(str)
        .str.lower()
    )

    brands = (
        df["brand"]
        .fillna("")
        .astype(str)
        .str.lower()
    )

    mask = (
        perfume_names.str.contains(query, regex=False)
        |
        brands.str.contains(query, regex=False)
    )

    return df[mask]


# ==================================================
# RECOMMANDATION CLASSIQUE
# ==================================================

def get_recommendations(
    df,
    perfume,
    version,
    number,
    min_votes
):

    from src.recommender import recommend

    tfidf_matrix = None
    embeddings = None

    # V4 : TF-IDF
    if version == 4:

        with st.spinner("Calcul de la matrice TF-IDF..."):

            _, tfidf_matrix = load_tfidf(df)

    # V5 : Embeddings IA
    elif version == 5:

        with st.spinner("Chargement des embeddings IA..."):

            embeddings = load_embeddings()

            if len(df) != embeddings.shape[0]:

                raise ValueError(
                    "Le nombre de parfums ne correspond pas "
                    "au nombre d'embeddings."
                )

    # Exécution de l'algorithme
    with st.spinner("Recherche des meilleurs parfums..."):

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


# ==================================================
# RECHERCHE EN LANGAGE NATUREL
# ==================================================

def natural_language_search(
    df,
    query,
    number,
    min_votes
):

    from src.recommender import recommend_by_query

    with st.spinner("Chargement des ressources IA..."):

        embeddings = load_embeddings()

        model = load_ai_model()

    if len(df) != embeddings.shape[0]:

        raise ValueError(
            "Le nombre de parfums ne correspond pas "
            "au nombre d'embeddings."
        )

    with st.spinner("Analyse de votre demande..."):

        results = recommend_by_query(
            df,
            embeddings,
            model,
            query,
            nombre=number
        )

    # Le moteur documente un score query_score.
    # Le filtre de popularité peut être appliqué ici
    # sans modifier le classement sémantique.

    if results is not None and not results.empty:

        if "rating_count" in results.columns:

            results = results[
                results["rating_count"] >= min_votes
            ]

    return results


# ==================================================
# AFFICHAGE DES RESULTATS
# ==================================================

def display_results(results, score_column=None):

    if results is None or results.empty:

        st.warning(
            "Aucun parfum correspondant à votre recherche."
        )

        return

    st.success(
        f"{len(results)} parfum(s) recommandé(s) !"
    )

    for index, row in results.iterrows():

        perfume = row.get("perfume", "Parfum inconnu")

        brand = row.get("brand", "Marque inconnue")

        rating = row.get("rating", "Non disponible")

        rating_count = row.get(
            "rating_count",
            "Non disponible"
        )

        with st.container():

            st.markdown(
                f"""
                <div class="perfume-card">

                    <h3>🌸 {perfume}</h3>

                    <p>Marque : {brand}</p>

                    <p>Note moyenne : {rating}</p>

                    <p>Nombre d'avis : {rating_count}</p>

                </div>
                """,
                unsafe_allow_html=True
            )

            if score_column and score_column in results.columns:

                score = row[score_column]

                st.metric(
                    label="Score de similarité",
                    value=f"{score:.4f}"
                    if pd.notna(score)
                    else "Non disponible"
                )

            elif "query_score" in results.columns:

                score = row["query_score"]

                st.metric(
                    label="Score sémantique",
                    value=f"{score:.4f}"
                    if pd.notna(score)
                    else "Non disponible"
                )


# ==================================================
# INTERFACE PRINCIPALE
# ==================================================

def main():

    load_css()

    # En-tête
    st.markdown(
        '<div class="main-title">🌸 ScentMatch AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Découvrez votre prochain parfum grâce à l’intelligence artificielle.'
        '</div>',
        unsafe_allow_html=True
    )

    # Chargement du dataset
    try:

        df = load_data()

    except Exception as error:

        st.error(f"Erreur de chargement : {error}")

        st.info(
            "Vérifiez que le dataset est présent dans "
            "data/nettoyees/perfumes_nettoyes.csv."
        )

        return

    # Statistiques
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Parfums disponibles",
        len(df)
    )

    col2.metric(
        "Marques disponibles",
        df["brand"].nunique()
    )

    col3.metric(
        "Algorithmes",
        "5"
    )

    st.divider()

    # Barre latérale
    st.sidebar.title("⚙️ Paramètres")

    mode = st.sidebar.radio(
        "Type de recherche",
        [
            "Recherche par parfum",
            "Recherche en langage naturel"
        ]
    )

    number = st.sidebar.slider(
        "Nombre de recommandations",
        min_value=1,
        max_value=20,
        value=5
    )

    min_votes = st.sidebar.number_input(
        "Nombre minimum d'avis",
        min_value=0,
        max_value=100000,
        value=100,
        step=50
    )

    # ==================================================
    # MODE 1 : RECHERCHE PAR PARFUM
    # ==================================================

    if mode == "Recherche par parfum":

        st.header("🔎 Trouver des parfums similaires")

        query = st.text_input(
            "Rechercher un parfum ou une marque",
            placeholder="Exemple : Dior Sauvage"
        )

        if query:

            matches = search_perfumes(df, query)

            if matches.empty:

                st.warning("Aucun parfum trouvé.")

            else:

                options = []

                for index, row in matches.iterrows():

                    label = (
                        f"{row['perfume']} - {row['brand']}"
                    )

                    options.append(
                        (label, index)
                    )

                selected_label = st.selectbox(
                    "Sélectionnez le parfum exact",
                    [option[0] for option in options]
                )

                selected_index = next(
                    index
                    for label, index in options
                    if label == selected_label
                )

                selected_perfume = df.loc[
                    selected_index,
                    "perfume"
                ]

                st.write(
                    f"Parfum sélectionné : **{selected_label}**"
                )

                version = st.selectbox(
                    "Choisissez votre algorithme",
                    options=[1, 2, 3, 4, 5],
                    format_func=lambda x: {
                        1: "V1 - Accords communs",
                        2: "V2 - Similarité de Jaccard",
                        3: "V3 - Score combiné",
                        4: "V4 - TF-IDF",
                        5: "V5 - Embeddings IA"
                    }[x]
                )

                if st.button(
                    "✨ Trouver des recommandations",
                    use_container_width=True
                ):

                    try:

                        results = get_recommendations(
                            df,
                            selected_perfume,
                            version,
                            number,
                            min_votes
                        )

                        score_columns = {
                            1: "rating",
                            2: "jaccard_score",
                            3: "final_score",
                            4: "cosine_score",
                            5: "semantic_score"
                        }

                        display_results(
                            results,
                            score_columns[version]
                        )

                    except Exception as error:

                        st.error(
                            f"Erreur pendant la recommandation : {error}"
                        )

    # ==================================================
    # MODE 2 : RECHERCHE EN LANGAGE NATUREL
    # ==================================================

    else:

        st.header("🤖 Recherche intelligente")

        st.write(
            "Décrivez le parfum que vous recherchez "
            "avec vos propres mots."
        )

        query = st.text_area(
            "Votre description",
            placeholder=(
                "Exemple : Je cherche un parfum masculin "
                "avec des notes boisées, vanillées et épicées."
            ),
            height=120
        )

        st.caption(
            "Cette recherche utilise les embeddings "
            "du modèle Sentence Transformers."
        )

        if st.button(
            "🚀 Lancer la recherche intelligente",
            use_container_width=True
        ):

            if not query.strip():

                st.warning(
                    "Veuillez décrire le parfum recherché."
                )

            else:

                try:

                    results = natural_language_search(
                        df,
                        query,
                        number,
                        min_votes
                    )

                    display_results(
                        results,
                        "query_score"
                    )

                except Exception as error:

                    st.error(
                        f"Erreur pendant la recherche IA : {error}"
                    )

    # Pied de page
    st.divider()

    st.markdown(
        "<center> ScentMatch AI | Projet Python avancé </center>",
        unsafe_allow_html=True
    )


# ==================================================
# POINT D'ENTREE
# ==================================================

if __name__ == "__main__":

    main()