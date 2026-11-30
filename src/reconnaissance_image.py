import easyocr
import numpy as np
import re
from PIL import Image

#chargement du modele OCR (reconnaissance optique de caractere)
def load_ocr_model():

    reader = easyocr.Reader(
        ["en", "fr"],
        gpu=False
    )

    return reader

# Extraction du texte de la photo

def extract_text(image, reader):

    image = image.convert("RGB")

    image_array = np.array(image)

    resultats = reader.readtext(
        image_array,
        detail=0
    )

    return " ".join(resultats)

#Normalisation du texte

def normalize_text(text):

    text = str(text).lower()

    text = text.replace("-", " ")

    text = re.sub(r"[^\w\s]", "", text)

    return " ".join(text.split())

#Identification des parfums correspondants

def identify_perfume(df, text, nombre=5):

    mots_detectes = set(
        normalize_text(text).split()
    )

    if not mots_detectes:
        return df.iloc[0:0].copy()

    df = df.copy()

    def calculate_score(row):

        nom = normalize_text(row["perfume"])
        marque = normalize_text(row["brand"])

        mots_parfum = set(
            (nom + " " + marque).split()
        )

        intersection = mots_parfum & mots_detectes
        union = mots_parfum | mots_detectes

        if not union:
            return 0

        return len(intersection) / len(union)

    df["image_match_score"] = df.apply(
        calculate_score,
        axis=1
    )

    resultats = df[df["image_match_score"] > 0]

    return resultats.sort_values(
        "image_match_score",
        ascending=False
    ).head(nombre)

# pipeline, c'est le pipeline quoi..

def recognize_perfume(df, image, reader):

    texte = extract_text(image, reader)

    resultats = identify_perfume(df, texte)

    return texte, resultats