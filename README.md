# Movie Recommendation System

A content-based movie recommender built with Python. Search for a movie and get similar movies with posters, plus more movies from the same genre.

## Features
- TF-IDF + cosine similarity recommendations over ~44,000 movies
- FastAPI backend (`mv.py`) with search, details and recommendation endpoints
- Streamlit frontend (`app.py`) with movie posters
- Poster and movie data fetched from the TMDB API

## Tech Stack
Python, FastAPI, Streamlit, scikit-learn, pandas, httpx

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Create a `.env` file with your TMDB API key: `TMDB_API_KEY=your_key_here`
3. Start the API: `uvicorn mv:app --reload`
4. In a second terminal, start the website: `streamlit run app.py`

## Attribution
This product uses the TMDB API but is not endorsed or certified by TMDB.