import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Movie Recommender", layout="wide")
st.title("Movie Recommendation System")

@st.cache_data
def load_titles():
    r = requests.get(f"{API_URL}/titles", timeout=30)
    return r.json()


titles = load_titles()
query = st.selectbox(
    "Search for a movie",
    options=titles,
    index=None,
    placeholder="Type a movie name...",
)


def show_grid(cards, title_key, poster_key, cols_count=4):
    cols = st.columns(cols_count)
    for i, card in enumerate(cards):
        with cols[i % cols_count]:
            poster = card.get(poster_key)
            if poster:
                st.image(poster, use_container_width=True)
            st.caption(card.get(title_key, ""))


if st.button("Search") and query:
    try:
        r = requests.get(
            f"{API_URL}/movie/search",
            params={"query": query.strip()},
            timeout=60,
        )
    except requests.RequestException as e:
        st.error(f"Could not reach the API: {e}")
        st.stop()

    if r.status_code != 200:
        st.error(f"API error {r.status_code}: {r.text}")
        st.stop()

    data = r.json()
    details = data["movie_details"]

    left, right = st.columns([1, 2])
    with left:
        if details.get("poster_url"):
            st.image(details["poster_url"], use_container_width=True)
    with right:
        st.header(details["title"])
        st.write(f"Release date: {details.get('release_date')}")
        st.write(", ".join(g["name"] for g in details.get("genres", [])))
        st.write(details.get("overview") or "")

    st.subheader("Similar movies (TF-IDF)")
    tfidf_cards = [
        {
            "title": item["title"],
            "poster_url": (item.get("tmdb") or {}).get("poster_url"),
        }
        for item in data["tfidf_recommendations"]
    ]
    show_grid(tfidf_cards, "title", "poster_url")

    st.subheader("More movies in the same genre")
    show_grid(data["genre_recommendations"], "title", "poster_url")
