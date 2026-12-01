"""
ScentMatch AI
Application web développée avec Streamlit.

Cette application permet de rechercher des parfums
et d'obtenir des recommandations grâce aux algorithmes V1 à V5.
"""

import sys
from pathlib import Path
from hashlib import sha256

# Ajouter la racine du projet aux chemins Python
ROOT_DIR = Path(__file__).resolve().parent.parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
from html import escape
import streamlit as st
import pandas as pd

from PIL import Image

from src.reconnaissance_image import (
    load_ocr_model,
    recognize_perfume
)

from src.pub import (
    recherche_pub,
    recherche_echouay
)


# ==================================================
# CONFIGURATION
# ==================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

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
    st.html("""
<style>
:root {color-scheme: light;}
.stApp {background: radial-gradient(ellipse at 12% 8%, #dce8f7 0%, transparent 46%), radial-gradient(ellipse at 88% 30%, #e8dfef 0%, transparent 45%), linear-gradient(145deg,#f7f9fc,#e8edf4); color:#20242d; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"] {background:rgba(248,250,255,.62); backdrop-filter:blur(28px); border-right:1px solid rgba(255,255,255,.9);}
[data-testid="stSidebar"] .stMarkdown p {color:#505969;}
.block-container {max-width:1060px; padding-top:3rem; padding-bottom:3rem;}
h1,h2,h3 {color:#20242d !important; letter-spacing:-.035em; font-weight:650 !important;}
.hero {padding:40px 12px 32px; text-align:center;}
.eyebrow {font-size:11px; font-weight:650; letter-spacing:.19em; text-transform:uppercase; color:#65748c;}
.main-title {font-size:clamp(38px,6vw,68px); font-weight:670; letter-spacing:-.065em; line-height:1.12; color:#20242d; margin:14px 0;}
.subtitle {font-size:17px; color:#596576; max-width:540px; margin:auto; line-height:1.6;}
[data-testid="stMetric"], [data-testid="stVerticalBlockBorderWrapper"], [data-testid="stExpander"] {background:rgba(255,255,255,.48); border:1px solid rgba(255,255,255,.9) !important; border-radius:24px; box-shadow:0 10px 32px rgba(41,58,87,.07), inset 0 1px 0 rgba(255,255,255,.85); backdrop-filter:blur(24px);}
[data-testid="stMetric"] {padding:18px 22px;}
[data-testid="stMetricValue"] {font-size:30px; letter-spacing:-.05em;}
[data-testid="stTextInput"] [data-baseweb="input"], [data-testid="stNumberInput"] [data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {background:rgba(255,255,255,.72); border-radius:15px; border:1px solid rgba(125,143,170,.25);}
[data-testid="stFileUploaderDropzone"] {background:rgba(255,255,255,.55); border:1px dashed #a9b5c6; border-radius:20px;}
.stButton button, [data-testid="stLinkButton"] a {border-radius:999px !important; border:1px solid rgba(255,255,255,.9) !important; background:rgba(255,255,255,.75); color:#26354b !important; box-shadow:0 4px 14px rgba(50,65,90,.08); font-weight:600; min-height:44px; transition:background .15s,box-shadow .15s;}
.stButton button[kind="primary"] {background:#263b57; color:white !important; border-color:#263b57 !important;}
.stButton button:hover, [data-testid="stLinkButton"] a:hover {box-shadow:0 5px 18px rgba(40,65,100,.18); border-color:#a5b7cd !important;}
.perfume-card {padding:8px 4px 12px;}
.perfume-card h3 {font-size:26px; margin:6px 0 10px;}
.perfume-brand {font-size:11px; color:#65748c; letter-spacing:.12em; text-transform:uppercase; font-weight:650;}
.perfume-meta {display:flex; flex-wrap:wrap; gap:10px; margin-top:12px;}
.perfume-meta span {background:rgba(255,255,255,.72); border:1px solid #fff; padding:7px 12px; border-radius:999px; font-size:13px; color:#34445b;}
.footer {text-align:center; color:#667387; font-size:12px; letter-spacing:.08em; margin:32px 0 8px;}
@media (max-width:640px) {.block-container {padding-top:2rem;} .hero {padding:25px 0;} [data-testid="stMetric"] {padding:12px;}}
</style>
""")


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

@st.cache_data(ttl=86400)
def get_advertisement(brand, perfume):

    return recherche_pub(
        brand,
        perfume,
        st.secrets["YOUTUBE_API_KEY"]
    )


# ==================================================
# CHARGEMENT DES RESSOURCES IA
# ==================================================

@st.cache_resource
def load_tfidf(df):

    from src.vectorisation import vectorize_tfidf

    vectorizer, matrix = vectorize_tfidf(df)

    return vectorizer, matrix


@st.cache_resource
def load_embeddings():

    from src.vectorisation import load_embeddings as load_vectors

    if not EMBEDDINGS_PATH.exists():

        raise FileNotFoundError(
            "Les embeddings sont introuvables. "
            "Exécutez d'abord src/vectorisation.py."
        )

    return load_vectors(EMBEDDINGS_PATH)


@st.cache_resource
def load_ai_model():

    from src.vectorisation import load_model

    return load_model()

@st.cache_resource
def get_ocr_model():

    return load_ocr_model()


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
        st.warning("Aucun parfum correspondant à votre recherche.")
        return
    st.subheader("Votre sélection")
    st.caption(f"{len(results)} fragrances à découvrir")
    for rank, (index, row) in enumerate(results.iterrows(), 1):
        perfume = str(row.get("perfume", "Parfum inconnu")).replace("-", " ").title()
        brand = str(row.get("brand", "Marque inconnue")).replace("-", " ").title()
        rating = row.get("rating", "—")
        votes = row.get("rating_count", "—")
        url = row.get("url", "")
        score = row.get(score_column) if score_column else None
        with st.container(border=True):
            st.html(f"""
                <div class="perfume-card">
                  <div class="perfume-brand">{rank:02d} &nbsp; / &nbsp; {escape(brand)}</div>
                  <h3>{escape(perfume)}</h3>
                  <div class="perfume-meta">
                    <span>Note · {escape(str(rating))}/5</span>
                    <span>{escape(str(votes))} avis</span>
                  </div>
                </div>
            """)
            if score_column != "rating" and score is not None and pd.notna(score):
                st.caption(f"Score de recommandation · {score * 100:.2f} %")
            if isinstance(url, str) and url.startswith("https://"):
                st.link_button("Fiche Fragrantica ↗", url)
            with st.expander("Campagne vidéo"):
                try:
                    video_url = get_advertisement(brand, perfume)
                    if video_url:
                        st.video(video_url)
                    else:
                        st.info("Aucune vidéo trouvée.")
                except Exception:
                    st.info("Vidéo temporairement indisponible.")
                st.link_button("Rechercher sur YouTube ↗", recherche_echouay(brand, perfume))


# ==================================================
# INTERFACE PRINCIPALE
# ==================================================

def main():

    load_css()

    st.html("""
        <div class="hero">
            <div class="eyebrow">ScentMatch AI &nbsp;</div>
            <div class="main-title">Trouvez votre signature. GRACE A NOUS</div>
            <div class="subtitle">Explorez les fragrances qui vous ressemblent, à partir d’un parfum, de vos envies ou d’une photo.</div>
        </div>
    """)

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
    st.sidebar.title("ScentMatch")
    st.sidebar.caption("PERSONNALISER LA RECHERCHE")

    mode = st.radio(
        "Type de recherche",
        [
            "Recherche par parfum",
            "Recherche en langage naturel",
            "Recherche par photo"
        ],
        horizontal=True,
        label_visibility="collapsed"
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

        st.header("Explorez des parfums similaires")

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
                    "Trouver des recommandations",
                    type="primary",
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

    elif mode == "Recherche en langage naturel":

        st.header("Décrivez vos envies")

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
            "Trouver ma fragrance",
            type="primary",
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

    elif mode == "Recherche par photo":

        st.header("Identifiez votre parfum")

        photo = st.file_uploader("Importez une photo du flacon", type=["jpg", "jpeg", "png"])
        fingerprint = sha256(photo.getvalue()).hexdigest() if photo is not None else None
        if st.session_state.get("photo_fingerprint") != fingerprint:
            st.session_state["photo_fingerprint"] = fingerprint
            st.session_state.pop("photo_matches", None)
            st.session_state.pop("photo_text", None)
            st.session_state.pop("photo_selection", None)
        if photo is not None:
            try:
                image = Image.open(photo).convert("RGB")
                st.image(image, width=250)
                if st.button("Identifier le parfum", type="primary"):
                    with st.spinner("Analyse de la photo..."):
                        texte, matches = recognize_perfume(df, image, get_ocr_model())
                        st.session_state["photo_matches"] = matches
                        st.session_state["photo_text"] = texte
                if "photo_matches" in st.session_state:
                    matches = st.session_state["photo_matches"]
                    st.caption("Texte détecté : " + st.session_state["photo_text"])
                    if matches.empty:
                        st.warning("Parfum non identifié.")
                    else:
                        selected_index = st.selectbox(
                            "Confirmez votre parfum", matches.index.tolist(),
                            format_func=lambda i: f"{df.loc[i, 'perfume']} - {df.loc[i, 'brand']}",
                            key="photo_selection"
                        )
                        perfume = df.loc[selected_index, "perfume"]
                        if st.button("Recommander des parfums similaires", type="primary"):
                            results = get_recommendations(df, perfume, 5, number, min_votes)
                            display_results(results, "semantic_score")
            except Exception as error:
                st.error(f"Erreur pendant l’analyse : {error}")

    # Pied de page
    st.divider()

    st.html('<div class="footer">SCENTMATCH AI &nbsp; · &nbsp; PROJET PYTHON AVANCÉ</div>')


# ==================================================
# POINT D'ENTREE
# ==================================================

if __name__ == "__main__":

    main()