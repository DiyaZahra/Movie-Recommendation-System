# Movie Recommendation System

A content-based movie recommender. Pick a movie and get similar movies with posters, plus more popular movies from the same genre.

**Live demo:** [https://movie-recommendation-system-jy4.streamlit.app/](https://movie-recommendation-system-jy4.streamlit.app/cf)

<!-- Add a screenshot: save it as screenshot.png in the repo, then uncomment the line below -->
<!-- ![App screenshot](screenshot.png) -->

## Features
- Searchable dropdown over ~44,000 movies
- Movie details: poster, release date, genres and overview (via the TMDB API)
- Similar movies ranked by TF-IDF + cosine similarity
- More movies from the same genre, sorted by popularity
- Deployed on Streamlit Community Cloud

## How It Works
1. Each movie's text (title, overview, genres, tagline) was combined into a single `tags` field and vectorized with TF-IDF.
2. For the selected movie, cosine similarity is computed against every other movie and the top matches are returned.
3. Posters and movie details are fetched live from the TMDB API.

## Tech Stack
Python, Streamlit, scikit-learn, pandas, TMDB API

## Project Structure
| File | Purpose |
|------|---------|
| `app.py` | Streamlit app (UI, recommendations, TMDB calls) |
| `mv.py` | Standalone FastAPI version of the backend (optional) |
| `df.pkl`, `indices.pkl`, `tfidf.pkl`, `tfidf_matrix.pkl` | Pre-computed data and TF-IDF model |
| `requirements.txt` | Python dependencies |

## Run Locally
1. Clone the repo: