# ScentMatch AI

Système de recommandation de parfums développé dans le cadre du cours de Python avancé. Le moteur compare les accords, les notes olfactives et les représentations vectorielles des parfums. Il propose également une recherche en langage naturel.

## État du projet

La branche `recommendation` contient la préparation des données, les cinq méthodes de recommandation et la recherche sémantique. L'évaluation comparative, les tests automatisés, les utilitaires de saisie et les interfaces restent à finaliser.

## Architecture

```text
ScentMatch-AI/
├── data/
│   ├── raw/fra_cleaned.csv
│   └── nettoyees/perfumes_nettoyes.csv
├── models/embeddings.npy
├── notebooks/
│   ├── 01_exploration.ipynb
│   ├── 02_recommendation.ipynb
│   └── 03_evaluation.ipynb
├── src/
│   ├── __init__.py
│   ├── process.py
│   ├── vectorization.py
│   ├── recommender.py
│   └── utils.py
├── tests/test_recommender.py
├── main.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

Les fichiers CSV et NPY sont des ressources locales, non versionnées. Les fichiers d'évaluation et d'interface sont prévus dans l'architecture mais ne sont pas encore considérés comme opérationnels.

## Installation (Windows / PowerShell)

Après acceptation de l'invitation GitHub :

```powershell
git clone https://github.com/Hamkoura/ScentMatch-AI.git
cd ScentMatch-AI
git fetch origin
git switch -c evaluation origin/recommendation
# Pour le développeur interface, utiliser application au lieu de evaluation.
git push -u origin HEAD
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Si la branche de travail existe déjà à distance, utiliser `git switch --track origin/evaluation` (ou `origin/application`) plutôt que de la recréer. Adapter l'URL si le dépôt a un autre nom. Sélectionner l'interpréteur `.venv` dans PyCharm ou dans le kernel du notebook.

Dépendances attendues : pandas, numpy, matplotlib, scikit-learn, sentence-transformers, jupyter, ipykernel, pytest et streamlit. Vérifier qu'elles figurent dans `requirements.txt`.

## Données et exécution

Le dataset provient de Fragrantica (fichier `fra_cleaned.csv`). La référence exacte et la licence de la source doivent être complétées avant diffusion. Récupérer auprès du responsable du dépôt les fichiers autorisés, ou télécharger le dataset depuis sa source d'origine.

Placer le CSV brut dans `data/raw/`. Si le CSV nettoyé et les embeddings correspondants sont fournis, les placer directement aux chemins indiqués dans l'arborescence. Sinon, depuis la racine :

```powershell
python src/process.py
python src/vectorization.py
python -m src.recommender
```

Le dernier module teste les cinq versions sur le parfum de référence défini dans son bloc d'exécution. Le premier téléchargement du modèle nécessite Internet. Si le CSV change, supprimer l'ancien fichier `models/embeddings.npy` et le régénérer : les lignes des embeddings doivent suivre exactement l'ordre du CSV. Une dimension identique ne garantit pas cet alignement.

## Documentation des modules

### `src/process.py`

| Fonction | Rôle |
|---|---|
| `load_data(path)` | Lecture du CSV brut (séparateur `;`, décimale `,`, encodage Latin-1 selon la configuration retenue). |
| `clean_data(df)` | Sélection, renommage, traitement des doublons et identifiants manquants. |
| `normalize_data(df)` | Normalisation des notes et accords. |
| `create_features(df)` | Construction des colonnes `accords` et `olfactory_profile`. |
| `export_data(df, path)` | Export UTF-8, séparateur `;`, décimale `.`. |
| `preprocess(input_path, output_path)` | Pipeline de préparation complet. |

### `src/vectorization.py`

| Fonction | Rôle / résultat |
|---|---|
| `tokenize_profile(texte)` | Découpe sur les virgules en conservant les expressions composées. |
| `vectorize_tfidf(df)` | Renvoie `(vectorizer, tfidf_matrix)`. |
| `load_model()` | Charge le modèle préentraîné `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. |
| `generate_embeddings(df, model)` | Produit une matrice de vecteurs de 384 dimensions. |
| `save_embeddings(embeddings, path)` | Enregistre la matrice en NPY. |
| `load_embeddings(path)` | Charge la matrice sauvegardée. |
| `encode_query(query, model)` | Vectorise une demande en langage naturel. |
| `vectorization_pipeline(df, output_path)` | Charge le modèle, génère et sauvegarde les embeddings. |

### `src/recommender.py`

| Version | Méthode | Colonne de score |
|---|---|---|
| V1 | Au moins un accord commun, classement par note | `rating` (et `accords_communs`) |
| V2 | Similarité de Jaccard, note en cas d'égalité | `jaccard_score` |
| V3 | 70 % Jaccard, 20 % note normalisée, 10 % popularité logarithmique normalisée | `final_score` |
| V4 | TF-IDF du profil complet et similarité cosinus | `cosine_score` |
| V5 | Embeddings MiniLM et similarité cosinus | `semantic_score` |
| Bonus | Similarité entre une description libre et les embeddings | `query_score` |

Fonctions communes : `extraire_accords(texte)`, `find_perfume(df, titre)`, `jaccard_similarity(a, b)`, `filter_candidates(df, index_reference=None, min_votes=100)`.

API principale : `recommend(df, titre, version=1, nombre=5, min_votes=100, tfidf_matrix=None, embeddings=None)` retourne un DataFrame classé. Les fonctions `recommend_v1` à `recommend_v3` prennent `(df, titre, nombre=5, min_votes=100)` ; V4 prend `(df, tfidf_matrix, titre, nombre=5, min_votes=100)` ; V5 prend `(df, embeddings, titre, nombre=5, min_votes=100)`.

Le score de similarité n'est pas une probabilité d'apprécier le parfum. La V5 n'est pas présumée meilleure que la V4.

## Exemples d'intégration

Depuis un fichier Python à la racine du dépôt :

```python
import pandas as pd
from src.vectorization import vectorize_tfidf, load_embeddings, load_model
from src.recommender import recommend, recommend_by_query

df = pd.read_csv('data/nettoyees/perfumes_nettoyes.csv',
                 sep=';', decimal='.', encoding='utf-8')
vectorizer, tfidf_matrix = vectorize_tfidf(df)
embeddings = load_embeddings('models/embeddings.npy')
assert len(df) == embeddings.shape[0]

resultats = recommend(df, 'sauvage', version=4, nombre=5,
                      tfidf_matrix=tfidf_matrix)
print(resultats[['perfume', 'brand', 'rating', 'cosine_score']])

resultats = recommend(df, 'sauvage', version=5, nombre=5,
                      embeddings=embeddings)

# Le modèle est nécessaire pour encoder une nouvelle description,
# mais pas pour comparer deux parfums déjà vectorisés.
model = load_model()
resultats = recommend_by_query(df, embeddings, model,
                              'Un parfum boisé et vanillé', nombre=5)
```

Le moteur recherche actuellement le premier résultat partiel si la logique initiale n'a pas été modifiée. Vérifier le parfum de référence (nom et marque). La recherche exacte, la sélection des résultats ambigus, les fautes de frappe et le filtre de genre sont à finaliser. Ne pas filtrer ou réordonner le DataFrame avant de transmettre les matrices sans réindexer ces dernières en conséquence.

## Travail restant et collaboration

- `evaluation` : notebook `03_evaluation.ipynb`, mêmes parfums de référence et paramètres pour les cinq versions, mesures de proximité et de diversité, notes moyennes, temps de réponse hors préparation (mesurer la préparation séparément), graphiques, interprétation et tests `pytest`.
- `application` : `utils.py`, `main.py`, `app.py` (Streamlit), validation des saisies, choix du parfum exact, choix de méthode, nombre de résultats, seuil d'avis, affichage des scores et recherche libre. Utiliser les fonctions du moteur sans dupliquer les algorithmes. Coordonner tout changement d'API avec le responsable de l'évaluation.

Les tests doivent vérifier le nombre de résultats, l'exclusion du parfum de référence, les seuils, les entrées invalides et les dimensions des vecteurs. Sans jugements utilisateurs, les métriques sont des indicateurs indirects, pas une preuve de préférence réelle.

Commandes prévues après réalisation des fichiers :

```powershell
python -m pytest tests/ -v
python main.py
python -m streamlit run app.py
```

Chaque membre travaille sur sa branche, fait des commits explicites et ouvre une Pull Request vers `recommendation`. Après intégration et validation, ouvrir une Pull Request finale de `recommendation` vers `main`.

Ne pas versionner `.venv/`, les caches, les tokens, les CSV ni les embeddings générés. Vérifier `git status` avant chaque commit.

## Limites et reproductibilité

Le modèle IA est généraliste et non spécialisé en parfumerie. Les pondérations de V3 et le seuil de 100 avis sont des choix initiaux à évaluer. Les signatures ci-dessus documentent le code élaboré pendant le projet ; vérifier leur concordance avec les fichiers effectivement présents dans le dépôt. Compléter la source exacte du dataset, les versions de dépendances et les résultats d'évaluation avant le rendu.
