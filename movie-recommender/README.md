# 🎬 Movie Recommender System

A collaborative filtering-based movie recommendation system built with Python, scikit-learn, and Streamlit.

## 🚀 Features

- **Item-Item Collaborative Filtering** using Cosine Similarity
- **Live Search** — search movies by partial title
- **Genre Breakdown** chart of recommended movies
- **Dataset Stats** in sidebar (ratings, users, movies)
- **Top Rated Movies** panel
- Auto-downloads the MovieLens dataset on first run

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| UI | Streamlit |
| ML | scikit-learn (cosine similarity) |
| Data | MovieLens Small Dataset (~100K ratings) |
| Language | Python 3.10+ |

## 📦 Installation & Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/movie-recommender.git
cd movie-recommender

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

The dataset (~6MB) will be downloaded automatically on first run.

## 📁 Project Structure

```
movie-recommender/
├── app.py            # Streamlit UI
├── recommender.py    # ML logic (collaborative filtering)
├── requirements.txt  # Python dependencies
├── README.md         # Project documentation
└── data/             # Auto-created on first run
    ├── movies.csv
    └── ratings.csv
```

## 🧠 How It Works

1. **Load Data** — MovieLens dataset (9,000+ movies, 100K+ ratings)
2. **Build Matrix** — User × Movie rating pivot table
3. **Compute Similarity** — Cosine similarity between all movie pairs
4. **Recommend** — For any movie, return top-N most similar movies

## 👤 Author

**Umra** · Computer Science Engineering (Data Science & ML)  
Jain College of Engineering & Technology, Hubballi · Batch 2023–2027

---
*Built as part of portfolio projects in ML & Data Science*
