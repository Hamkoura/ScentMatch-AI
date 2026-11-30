import requests
from urllib.parse import quote_plus

#recherche automatiquement une video

def recherche_pub(brand, perfume, api_key):

    brand = brand.replace("-", " ")
    perfume = perfume.replace("-", " ")

    query = (
        f"{brand} {perfume} "
        "official fragrance commercial"
    )

    url = "https://www.googleapis.com/youtube/v3/search"

    params = {
        "part": "snippet",
        "q": query,
        "type": "video",
        "maxResults": 1,
        "videoEmbeddable": "true",
        "key": api_key
    }

    response = requests.get(
        url,
        params=params,
        timeout=10
    )

    response.raise_for_status()

    data = response.json()

    videos = data.get("items", [])

    if not videos:
        return None

    video_id = videos[0]["id"]["videoId"]

    return f"https://www.youtube.com/watch?v={video_id}"

#fourniture du lien de recherche si l'API rencontre un probleme.
def recherche_echouay(brand, perfume):

    query = quote_plus(
        f"{brand} {perfume} official commercial"
    )

    return (
        "https://www.youtube.com/results?search_query="
        + query
    )