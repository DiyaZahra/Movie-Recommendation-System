import asyncio
import os
import pickle
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.metrics.pairwise import linear_kernel

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
load_dotenv()
TMDB_API_KEY = os.getenv("TMDB_API_KEY")
TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMG_500 = "https://image.tmdb.org/t/p/w500"

if not TMDB_API_KEY:
    raise RuntimeError("TMDB_API_KEY is missing. Add TMDB_API_KEY=xxxx to your .env file")

# ---------------------------------------------------------------------------
# Load pickle files
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "df.pkl"), "rb") as f:
    df = pickle.load(f)
with open(os.path.join(BASE_DIR, "indices.pkl"), "rb") as f:
    indices = pickle.load(f)
with open(os.path.join(BASE_DIR, "tfidf_matrix.pkl"), "rb") as f:
    tfidf_matrix = pickle.load(f)
with open(os.path.join(BASE_DIR, "tfidf.pkl"), "rb") as f:
    tfidf = pickle.load(f)

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(title="Movie Recommendation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class TMDBMovieCard(BaseModel):
    tmdb_id: int
    title: str
    poster_url: Optional[str] = None
    release_date: Optional[str] = None
    vote_average: Optional[float] = None


class TMDBMovieDetails(BaseModel):
    tmdb_id: int
    title: str
    overview: Optional[str] = None
    release_date: Optional[str] = None
    poster_url: Optional[str] = None
    backdrop_url: Optional[str] = None
    genres: List[dict] = []


class TFIDFRecItem(BaseModel):
    title: str
    score: float
    tmdb: Optional[TMDBMovieCard] = None


class SearchBundleResponse(BaseModel):
    query: str
    movie_details: TMDBMovieDetails
    tfidf_recommendations: List[TFIDFRecItem]
    genre_recommendations: List[TMDBMovieCard]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _norm_title(t: str) -> str:
    return str(t).strip().lower()


def make_img_url(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    return f"{TMDB_IMG_500}{path}"


def build_title_to_idx_map(indices: Any) -> Dict[str, int]:
    """Convert indices.pkl into a dict: normalized title -> row index."""
    title_to_idx: Dict[str, int] = {}
    try:
        for k, v in indices.items():
            title_to_idx[_norm_title(k)] = int(v)
    except Exception:
        raise RuntimeError("Could not understand the format of indices.pkl")
    return title_to_idx


TITLE_TO_IDX = build_title_to_idx_map(indices)


def get_local_idx_by_title(title: str) -> int:
    key = _norm_title(title)
    if key in TITLE_TO_IDX:
        return TITLE_TO_IDX[key]
    raise HTTPException(
        status_code=404,
        detail=f"Title not found in local dataset: '{title}'",
    )


# ---------------------------------------------------------------------------
# TMDB helpers
# ---------------------------------------------------------------------------
async def tmdb_get(path: str, params: Dict[str, Any]) -> Dict[str, Any]:
    q = dict(params)
    q["api_key"] = TMDB_API_KEY

    try:
        async with httpx.AsyncClient(timeout=20) as client:
            r = await client.get(f"{TMDB_BASE}{path}", params=q)
    except httpx.RequestError as e:
        raise HTTPException(
            status_code=502,
            detail=f"Could not connect to TMDB: {e}",
        )

    if r.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"TMDB error {r.status_code}: {r.text}",
        )

    return r.json()


async def tmdb_cards_from_results(
    results: List[dict], limit: int = 20
) -> List[TMDBMovieCard]:
    out: List[TMDBMovieCard] = []
    for m in (results or [])[:limit]:
        out.append(
            TMDBMovieCard(
                tmdb_id=int(m["id"]),
                title=m.get("title") or m.get("name") or "",
                poster_url=make_img_url(m.get("poster_path")),
                release_date=m.get("release_date"),
                vote_average=m.get("vote_average"),
            )
        )
    return out


async def tmdb_movie_details(movie_id: int) -> TMDBMovieDetails:
    data = await tmdb_get(f"/movie/{movie_id}", {"language": "en-US"})
    return TMDBMovieDetails(
        tmdb_id=int(data["id"]),
        title=data.get("title") or "",
        overview=data.get("overview"),
        release_date=data.get("release_date"),
        poster_url=make_img_url(data.get("poster_path")),
        backdrop_url=make_img_url(data.get("backdrop_path")),
        genres=data.get("genres", []) or [],
    )


async def tmdb_search_movies(query: str, page: int = 1) -> Dict[str, Any]:
    """Raw TMDB keyword search (multiple results)."""
    return await tmdb_get(
        "/search/movie",
        {
            "query": query,
            "include_adult": "false",
            "language": "en-US",
            "page": page,
        },
    )


async def tmdb_search_first(query: str) -> Optional[dict]:
    data = await tmdb_search_movies(query=query, page=1)
    results = data.get("results", [])
    return results[0] if results else None


# ---------------------------------------------------------------------------
# TF-IDF recommendations
# ---------------------------------------------------------------------------
def tfidf_recommend_titles(title: str, top_n: int = 10) -> List[tuple]:
    """Return a list of (title, score) most similar to the given title."""
    idx = get_local_idx_by_title(title)
    scores = linear_kernel(tfidf_matrix[idx], tfidf_matrix).flatten()
    order = scores.argsort()[::-1]

    out: List[tuple] = []
    for i in order:
        if int(i) == idx:
            continue
        out.append((str(df.iloc[int(i)]["title"]), float(scores[int(i)])))
        if len(out) >= top_n:
            break
    return out


async def attach_tmdb_card(title: str, score: float) -> TFIDFRecItem:
    card = None
    try:
        hit = await tmdb_search_first(title)
        if hit:
            cards = await tmdb_cards_from_results([hit], limit=1)
            card = cards[0] if cards else None
    except HTTPException:
        card = None
    return TFIDFRecItem(title=title, score=score, tmdb=card)


async def tfidf_with_posters(title: str, top_n: int = 10) -> List[TFIDFRecItem]:
    pairs = tfidf_recommend_titles(title, top_n)
    return list(await asyncio.gather(*[attach_tmdb_card(t, s) for t, s in pairs]))


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/titles")
def titles() -> List[str]:
    return df["title"].astype(str).tolist()


@app.get("/tmdb/search", response_model=List[TMDBMovieCard])
async def tmdb_search(query: str = Query(..., min_length=1), page: int = 1):
    data = await tmdb_search_movies(query=query, page=page)
    return await tmdb_cards_from_results(data.get("results", []), limit=20)


@app.get("/movie/id/{tmdb_id}", response_model=TMDBMovieDetails)
async def movie_details(tmdb_id: int):
    return await tmdb_movie_details(tmdb_id)


@app.get("/recommend/tfidf", response_model=List[TFIDFRecItem])
async def recommend_tfidf(
    title: str = Query(..., min_length=1),
    top_n: int = Query(10, ge=1, le=30),
):
    return await tfidf_with_posters(title, top_n)


@app.get("/movie/search", response_model=SearchBundleResponse)
async def search_bundle(
    query: str = Query(..., min_length=1),
    tfidf_top_n: int = Query(12, ge=1, le=30),
    genre_limit: int = Query(12, ge=1, le=30),
):
    best = await tmdb_search_first(query)
    if not best:
        raise HTTPException(status_code=404, detail=f"No TMDB movie found for: {query}")

    details = await tmdb_movie_details(int(best["id"]))

    # TF-IDF recommendations: try the TMDB title first, then the raw query
    tfidf_items: List[TFIDFRecItem] = []
    for candidate in (details.title, query):
        try:
            tfidf_items = await tfidf_with_posters(candidate, tfidf_top_n)
            break
        except HTTPException:
            continue

    # Genre recommendations from TMDB (first genre of the movie)
    genre_recs: List[TMDBMovieCard] = []
    if details.genres:
        discover = await tmdb_get(
            "/discover/movie",
            {
                "with_genres": details.genres[0]["id"],
                "language": "en-US",
                "sort_by": "popularity.desc",
                "page": 1,
            },
        )
        cards = await tmdb_cards_from_results(
            discover.get("results", []), limit=genre_limit + 1
        )
        genre_recs = [c for c in cards if c.tmdb_id != details.tmdb_id][:genre_limit]

    return SearchBundleResponse(
        query=query,
        movie_details=details,
        tfidf_recommendations=tfidf_items,
        genre_recommendations=genre_recs,
    )