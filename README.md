# ScentMatch AI
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Version](https://img.shields.io/badge/Version-1.0-success)

## Présentation

ScentMatch AI est un système intelligent de recommandation
de parfums développé dans le cadre du cours de Python avancé
en deuxième année de Bachelor Intelligence Artificielle à
l'ECE Paris.

L'application combine le Data Engineering, le Natural
Language Processing (NLP), la Computer Vision et plusieurs
algorithmes de recommandation afin d'aider les utilisateurs
à découvrir de nouvelles fragrances adaptées à leurs
préférences olfactives.

L'application dispose d'une interface Streamlit.

## Problématique

Comment recommander des parfums pertinents à un utilisateur
en exploitant leurs caractéristiques olfactives, les
évaluations des consommateurs, le langage naturel et
la reconnaissance d'images ?

## Fonctionnalités

- Recherche par nom de parfum ou par marque.
- 5 algorithmes de recommandation.
- Recherche en langage naturel.
- Reconnaissance de parfums à partir d'une photographie.
- Extraction automatique du texte avec EasyOCR.
- Nombre de recommandations personnalisable.
- Filtrage par nombre minimum d'avis.
- Affichage des scores de recommandation.
- Liens directs vers Fragrantica.
- Recherche et intégration de vidéos publicitaires YouTube.
- Mise en cache des modèles et des ressources.

## Démonstration

### Interface principale

![Interface principale](assets/screenshots/home.png)

### Recherche par parfum

![Recommandations](assets/screenshots/recommendation.png)

### Recherche en langage naturel

![Recherche sémantique](assets/screenshots/semantic.png)

### Reconnaissance par photo

![Reconnaissance OCR](assets/screenshots/ocr.png)

## Algorithmes de recommandation

| Version | Méthode | Description |
|---------|---------|-------------|
| V1 | Baseline | Accords olfactifs communs et classement par note |
| V2 | Jaccard | Similarité entre ensembles d'accords olfactifs |
| V3 | Score pondéré | Combinaison de la similarité, de la note et de la popularité |
| V4 | TF-IDF | Vectorisation textuelle et similarité cosinus |
| V5 | Semantic Embeddings | Vectorisation avec un modèle IA préentraîné |

### V1 — Recommandation classique

Sélection des parfums possédant au moins un accord
olfactif commun avec le parfum de référence, puis
classement selon leur note moyenne.

### V2 — Similarité de Jaccard

Calcul de la proximité entre deux ensembles d'accords
olfactifs à partir de leur intersection et de leur union.

### V3 — Score pondéré

Le score final combine trois critères :

- 70 % : similarité olfactive.
- 20 % : note moyenne.
- 10 % : popularité.

La popularité est normalisée à l'aide d'une
transformation logarithmique.

### V4 — TF-IDF

Transformation des profils olfactifs en vecteurs
numériques en tenant compte de l'importance statistique
des caractéristiques dans le dataset.

Les recommandations sont obtenues grâce à la
similarité cosinus.

### V5 — Embeddings sémantiques

Utilisation du modèle préentraîné :

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

Chaque profil olfactif est représenté par un embedding
de 384 dimensions.

Les embeddings sont sauvegardés afin d'éviter de
vectoriser l'intégralité du dataset à chaque lancement.

## Recherche en langage naturel

L'utilisateur peut décrire directement le parfum
qu'il recherche.

Exemple :

> Je recherche un parfum boisé, ambré, avec de la
> vanille et des notes épicées.

La description est transformée en embedding, puis
comparée aux représentations vectorielles des parfums.

## Reconnaissance par photo

L'utilisateur peut importer une photographie d'un flacon.

Le processus repose sur les étapes suivantes :

1. Importation de l'image.
2. Traitement de l'image avec Pillow.
3. Extraction du texte avec EasyOCR.
4. Normalisation du texte détecté.
5. Comparaison avec les noms et marques du dataset.
6. Confirmation du parfum par l'utilisateur.
7. Recommandation de parfums similaires avec la V5.

Cette fonctionnalité combine la reconnaissance optique
de caractères et le moteur de recommandation sémantique.

## Architecture fonctionnelle

```mermaid
flowchart TD
    A[Utilisateur] --> B[Interface Streamlit]
    B --> C[Recherche par parfum]
    B --> D[Recherche par description]
    B --> E[Recherche par photo]
    E --> F[EasyOCR]
    F --> G[Identification du parfum]
    G --> H[Moteur de recommandation]
    C --> H
    D --> H
    I[Dataset nettoyé] --> H
    J[TF-IDF et Embeddings] --> H
    H --> K[Parfums recommandés]
    K --> L[Fragrantica]
    K --> M[YouTube Data API]
```

## Structure du projet

```text
ScentMatch-AI/
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   ├── raw/
│   └── nettoyees/
│
├── models/
│   └── embeddings.npy
│
├── notebooks/
│   ├── Exploration des données
│   ├── Recommandation
│   ├── Evaluation
│   └── Reconnaissance par photo
│
├── src/
│   ├── process.py
│   ├── recommender.py
│   ├── vectorisation.py
│   ├── reconnaissance_image.py
│   ├── pub.py
│   └── utils.py
│
├── tests/
│   ├── main.py
│   └── app.py
│
├── assets/
├── requirements.txt
├── .gitignore
└── README.md
```

## Technologies utilisées

| Domaine | Technologies |
|---------|-------------|
| Programmation | Python |
| Data Engineering | Pandas, NumPy |
| Data Visualization | Matplotlib |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF, Sentence Transformers |
| Deep Learning | PyTorch |
| Computer Vision | EasyOCR, Pillow |
| API REST | Requests, YouTube Data API v3 |
| Interface graphique | Streamlit, HTML, CSS |
| Tests | Pytest |
| Versioning | Git, GitHub |
| Environnement | Jupyter Notebook, PyCharm |

## Dataset

Le projet exploite un dataset de parfums contenant
notamment les caractéristiques suivantes :

- Nom du parfum.
- Marque.
- Genre.
- Année de sortie.
- Note moyenne.
- Nombre d'évaluations.
- Notes de tête, de cœur et de fond.
- Accords olfactifs.
- Lien Fragrantica.

### Préparation des données

- Analyse exploratoire.
- Traitement des valeurs manquantes.
- Suppression des doublons.
- Normalisation des données.
- Feature Engineering.
- Construction des profils olfactifs.
- Génération des embeddings.

Source du dataset : à compléter avec le lien original
et les conditions de réutilisation.

## Installation

### 1. Cloner le dépôt

```bash
git clone -b final/v1.0 https://github.com/Hamkoura/ScentMatch-AI.git
cd ScentMatch-AI
```

### 2. Créer un environnement virtuel

Sous Windows :

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Sous Linux ou macOS :

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Installer les dépendances

```bash
python -m pip install -r requirements.txt
```

### 4. Préparer les données

Récupérer le dataset original et le placer dans :

```text
data/raw/fra_cleaned.csv
```

Exécuter le pipeline de preprocessing :

```bash
python src/process.py
```

### 5. Générer les embeddings

```bash
python src/vectorisation.py
```

Les embeddings seront disponibles dans :

```text
models/embeddings.npy
```

Une connexion Internet est nécessaire lors du premier
téléchargement des modèles préentraînés.

### 6. Configurer l'API YouTube

Activer YouTube Data API v3 depuis Google Cloud Console,
puis créer une clé API.

Créer le fichier suivant :

```text
.streamlit/secrets.toml
```

Ajouter :

```toml
YOUTUBE_API_KEY = "VOTRE_CLE_API"
```

Ce fichier ne doit jamais être publié sur GitHub.

## Lancement de l'application

Depuis la racine du projet :

```bash
python -m streamlit run tests/app.py
```

L'application est accessible à l'adresse :

http://localhost:8501

## Evaluation des performances

Les cinq algorithmes sont comparés selon plusieurs critères :

- Similarité olfactive.
- Notes moyennes des recommandations.
- Accords olfactifs communs.
- Temps d'exécution.
- Popularité.
- Pertinence qualitative.

Les résultats et visualisations sont disponibles dans
le notebook d'évaluation.

## Limites

- Les recommandations dépendent de la qualité du dataset.
- Les évaluations des consommateurs sont subjectives.
- La reconnaissance OCR nécessite des inscriptions lisibles.
- La similarité sémantique ne garantit pas une
  similarité olfactive parfaite.
- Les vidéos YouTube ne correspondent pas nécessairement
  à des campagnes publicitaires officielles.
- L'utilisation de l'API YouTube dépend de ses quotas.
- Les embeddings doivent être régénérés si les données
  correspondantes sont modifiées ou réorganisées.

## Perspectives d'amélioration

- Reconnaissance visuelle des flacons avec CLIP.
- Recommandations personnalisées selon un profil utilisateur.
- Intégration de filtres par genre et par prix.
- Utilisation d'une base de données vectorielle.
- Amélioration du classement des vidéos publicitaires.
- Déploiement de l'application en ligne.

## Equipe

Projet réalisé KANDINE Omar, BOUCHNOUA Mehdi et BARRO Rayan

| Membre | Contributions |
|--------|--------------|
| KANDINE Omar | Data Engineering, algorithmes de recommandation, NLP, embeddings, OCR, API YouTube, intégration et refonte graphique |
| BARRO Rayan | Interface Streamlit de base, documentation finale, base du programme principal
|BOUCHENOUA Mehdi | Mise en place des Fonctions utilitaires, evaluation comparative et tests automatisés.
