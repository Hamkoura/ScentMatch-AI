import streamlit as st

from src.utils import (
    load_perfumes,
    load_embeddings,
    format_results
)

from src.vectorisation import (
    vectorize_tfidf,
    load_model
)

from src.recommender import (
    recommend,
    recommend_by_query
)

st.set_page_config(
    page_title="ScentMatch AI",
    page_icon="🧴",
    layout="wide"
)

st.title("ScentMatch AI")

st.caption("Nous vous aidons a trouver votre NOUVEAU PARFUM SIGNATURE")

st.divider()

@st.cache_data
def get_data():
    return load_perfumes()


@st.cache_data
def get_embeddings(nombre_lignes):
    return load_embeddings(
        expected_rows=nombre_lignes
    )


@st.cache_resource
def get_tfidf(df):
    return vectorize_tfidf(df)


@st.cache_resource
def get_model():
    return load_model()
def afficher_resultats(resultats):

    if resultats.empty:
        st.warning("Aucun parfum correspondant.")
        return

    st.success(
        f"{len(resultats)} parfums recommandés"
    )

    colonnes_supplementaires = [
        "gender",
        "accords",
        "accords_communs",
        "jaccard_score",
        "final_score",
        "cosine_score",
        "semantic_score",
        "query_score"
    ]

    tableau = format_results(
        resultats,
        extra_cols=colonnes_supplementaires
    )

    st.dataframe(
        tableau,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Votre sélection")

    for _, parfum in resultats.iterrows():

        with st.container(border=True):

            nom = str(parfum["perfume"])
            nom = nom.replace("-", " ").title()

            marque = str(parfum["brand"])
            marque = marque.replace("-", " ").title()

            st.subheader(nom)

            st.caption(marque)

            col1, col2 = st.columns(2)

            col1.metric(
                "Note moyenne",
                f'{parfum["rating"]}/5'
            )

            col2.metric(
                "Nombre d'avis",
                parfum["rating_count"]
            )

            st.write(
                "Accords olfactifs :",
                parfum["accords"]
            )

            if "url" in parfum.index:
                url = str(parfum["url"])

                if url.startswith(("https://", "http://")):
                    st.markdown(
                        f"[Découvrir le parfum]({url})"
                    )

df = get_data()


st.sidebar.header("Paramètres")

mode = st.sidebar.radio(
    "Mode de recherche",
    ["Par parfum", "Par description"]
)

nombre = st.sidebar.slider(
    "Nombre de recommandations",
    min_value=1,
    max_value=20,
    value=5
)

min_votes = st.sidebar.selectbox(
    "Nombre minimum d'avis",
    [0, 50, 100, 500, 1000],
    index=2
)

if mode == "Par parfum":

    st.header("Trouvez des parfums similaires")

    titre = st.text_input(
        "Nom du parfum",
        placeholder="Exemple : oud-wood"
    )

    versions = {
        "V1 - Recommandation classique": 1,
        "V2 - Similarité de Jaccard": 2,
        "V3 - Score pondéré": 3,
        "V4 - TF-IDF": 4,
        "V5 - Intelligence artificielle": 5
    }

    methode = st.selectbox(
        "Algorithme de recommandation",
        list(versions.keys()),
        index=4
    )

    version = versions[methode]

    if st.button("Recommander", type="primary"):

        if not titre.strip():
            st.warning("Veuillez saisir un parfum.")

        else:
            try:
                with st.spinner("Recherche en cours..."):

                    tfidf_matrix = None
                    embeddings = None

                    if version == 4:
                        _, tfidf_matrix = get_tfidf(df)

                    if version == 5:
                        embeddings = get_embeddings(len(df))

                    resultats = recommend(
                        df,
                        titre.strip(),
                        version=version,
                        nombre=nombre,
                        min_votes=min_votes,
                        tfidf_matrix=tfidf_matrix,
                        embeddings=embeddings
                    )

                afficher_resultats(resultats)

            except Exception as e:
                st.error(str(e))


else:

    st.header("Décrivez votre parfum idéal")

    query = st.text_area(
        "Quelles senteurs recherchez-vous ?",
        placeholder=(
            "Je recherche un parfum boisé, "
            "vanillé et épicé."
        )
    )

    if st.button("Trouver mon parfum", type="primary"):

        if not query.strip():
            st.warning("Veuillez saisir une description.")

        else:
            try:
                with st.spinner("Analyse de votre demande..."):

                    model = get_model()
                    embeddings = get_embeddings(len(df))

                    resultats = recommend_by_query(
                        df,
                        embeddings,
                        model,
                        query,
                        nombre=nombre,
                        min_votes=min_votes
                    )

                afficher_resultats(resultats)

            except Exception as e:
                st.error(str(e))