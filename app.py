import os
import pickle
from concurrent.futures import ThreadPoolExecutor

import requests
import streamlit as st
from dotenv import load_dotenv
from sklearn.metrics.pairwise import linear_kernel

load_dotenv()

TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMG = "https://image.tmdb.org/t/p/w500"

st.set_page_config(page_title="Movie Recommender", layout="wide")


def get_api_key():
    try:
        return st.secrets["TMDB_API_KEY"]
    except Exception:
        return os.getenv("TMDB_API_KEY")


API_KEY = get_api_key()
if not API_KEY:
    st.error("TMDB_API_KEY is missing. Add it to .env (local) or Streamlit secrets (cloud).")
    st.stop()


@st.cache_resource
def load_data():
    base = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base, "df.pkl"), "rb") as f:
        df = pickle.load(f)
    with open(os.path.join(base, "indices.pkl"), "rb") as f:
        indices = pickle.load(f)
    with open(os.path.join(base, "tfidf_matrix.pkl"), "rb") as f:
        tfidf_matrix = pickle.load(f)
    title_to_idx = {str(k).strip().lower(): int(v) for k, v in indices.items()}
    return df, tfidf_matrix, title_to_idx


df, tfidf_matrix, title_to_idx = load_data()


def tmdb_get(path, params):
    q = dict(params)
    q["api_key"] = API_KEY
    try:
        r = requests.get(f"{TMDB_BASE}{path}", params=q, timeout=15)
        if r.status_code == 200:
            return r.json()
    except requests.RequestException:
        pass
    return None


def poster_for(title):
    data = tmdb_get("/search/movie", {"query": title, "include_adult": "false"})
    results = (data or {}).get("results", [])
    if results and results[0].get("poster_path"):
        return TMDB_IMG + results[0]["poster_path"]
    return None


def similar_movies(title, n=12):
    idx = title_to_idx.get(str(title).strip().lower())
    if idx is None:
        return []
    scores = linear_kernel(tfidf_matrix[idx], tfidf_matrix).flatten()
    order = scores.argsort()[::-1]
    names = []
    for i in order:
        if int(i) == idx:
            continue
        names.append(str(df.iloc[int(i)]["title"]))
        if len(names) >= n:
            break
    with ThreadPoolExecutor(max_workers=8) as pool:
        posters = list(pool.map(poster_for, names))
    return [{"title": t, "poster": p} for t, p in zip(names, posters)]


def show_grid(cards, cols_count=4):
    cols = st.columns(cols_count)
    for i, card in enumerate(cards):
        with cols[i % cols_count]:
            if card.get("poster"):
                st.image(card["poster"], use_container_width=True)
            st.caption(card.get("title", ""))


st.title("Movie Recommendation System")

query = st.selectbox(
    "Search for a movie",
    options=df["title"].astype(str).tolist(),
    index=None,
    placeholder="Type a movie name...",
)

if st.button("Search") and query:
    hit = tmdb_get("/search/movie", {"query": query, "include_adult": "false"})
    results = (hit or {}).get("results", [])
    details = tmdb_get(f"/movie/{results[0]['id']}", {"language": "en-US"}) if results else None

    if details:
        left, right = st.columns([1, 2])
        with left:
            if details.get("poster_path"):
                st.image(TMDB_IMG + details["poster_path"], use_container_width=True)
        with right:
            st.header(details.get("title", query))
            st.write(f"Release date: {details.get('release_date')}")
            st.write(", ".join(g["name"] for g in details.get("genres", [])))
            st.write(details.get("overview") or "")

    st.subheader("Similar movies")
    similar = similar_movies(query)
    if similar:
        show_grid(similar)
    else:
        st.info("No similar movies found for this title.")

    if details and details.get("genres"):
        discover = tmdb_get(
            "/discover/movie",
            {"with_genres": details["genres"][0]["id"], "sort_by": "popularity.desc"},
        )
        genre_cards = [
            {
                "title": m.get("title", ""),
                "poster": TMDB_IMG + m["poster_path"] if m.get("poster_path") else None,
            }
            for m in (discover or {}).get("results", [])
            if m.get("id") != details.get("id")
        ][:12]
        st.subheader("More movies in the same genre")
        show_grid(genre_cards)

st.caption("This product uses the TMDB API but is not endorsed or certified by TMDB.")
