import streamlit as st
import pandas as pd
from recommender import (
    load_data,
    build_user_movie_matrix,
    get_movie_similarity_matrix,
    get_recommendations,
    search_movies,
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🎬 Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.8rem;
            font-weight: 800;
            color: #E50914;
            text-align: center;
            margin-bottom: 0.2rem;
        }
        .sub-title {
            font-size: 1.1rem;
            color: #aaaaaa;
            text-align: center;
            margin-bottom: 2rem;
        }
        .metric-box {
            background: #1e1e1e;
            border-radius: 10px;
            padding: 1rem;
            text-align: center;
        }
        .rec-card {
            background: #1a1a2e;
            border-left: 4px solid #E50914;
            border-radius: 8px;
            padding: 0.8rem 1rem;
            margin-bottom: 0.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Load & Cache Data ─────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def get_cached_data():
    movies, ratings = load_data()
    user_movie_matrix = build_user_movie_matrix(ratings)
    sim_matrix = get_movie_similarity_matrix(user_movie_matrix)
    return movies, ratings, user_movie_matrix, sim_matrix


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🎬 Movie Recommender</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Collaborative Filtering · MovieLens Dataset · Built with scikit-learn</div>',
    unsafe_allow_html=True,
)
st.divider()

# ── Load Data ─────────────────────────────────────────────────────────────────
with st.spinner("⏳ Loading data and computing similarities... (only once!)"):
    try:
        movies, ratings, user_movie_matrix, sim_matrix = get_cached_data()
        data_loaded = True
    except Exception as e:
        st.error(f"❌ Failed to load data: {e}")
        data_loaded = False

if data_loaded:
    # ── Sidebar Stats ─────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("📊 Dataset Stats")
        st.metric("🎬 Total Movies", f"{len(movies):,}")
        st.metric("⭐ Total Ratings", f"{len(ratings):,}")
        st.metric("👤 Total Users", f"{ratings['userId'].nunique():,}")
        st.metric("📈 Avg Rating", f"{ratings['rating'].mean():.2f} / 5.0")

        st.divider()
        st.subheader("🔍 Search Movies")
        search_query = st.text_input("Type to search titles", placeholder="e.g. Batman")
        if search_query:
            results = search_movies(search_query, movies)
            if results:
                st.write("**Matches found:**")
                for title in results:
                    st.write(f"• {title}")
            else:
                st.write("No matches found.")

        st.divider()
        st.caption("Made by Umra · JCET · 2026")

    # ── Main Content ──────────────────────────────────────────────────────────
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("🔎 Find Similar Movies")
        movie_input = st.text_input(
            "Enter a movie title",
            placeholder="e.g. Toy Story, The Matrix, Inception",
            help="Type part of any movie title from the dataset.",
        )
        top_n = st.slider("Number of recommendations", min_value=5, max_value=20, value=10, step=1)

    with col2:
        st.subheader("⭐ Popular Movies")
        top_rated = (
            ratings.groupby("movieId")["rating"]
            .agg(["mean", "count"])
            .query("count >= 50")
            .sort_values("mean", ascending=False)
            .head(5)
        )
        popular = movies[movies["movieId"].isin(top_rated.index)][["movieId", "title"]].copy()
        popular["avg_rating"] = popular["movieId"].map(top_rated["mean"]).round(2)
        for _, row in popular.iterrows():
            st.write(f"⭐ {row['avg_rating']}  **{row['title']}**")

    st.divider()

    # ── Recommendations ───────────────────────────────────────────────────────
    if movie_input:
        with st.spinner(f"Finding movies similar to **{movie_input}**..."):
            recs, info = get_recommendations(
                movie_input, movies, user_movie_matrix, sim_matrix, top_n=top_n
            )

        if recs is None:
            st.warning(f"⚠️ {info}")
        else:
            st.success(f"✅ Showing {len(recs)} recommendations based on: **{info}**")

            # Display as styled table
            st.dataframe(
                recs.reset_index(drop=True),
                use_container_width=True,
                column_config={
                    "Match Score": st.column_config.ProgressColumn(
                        "Match Score",
                        format="%.3f",
                        min_value=0,
                        max_value=1,
                    ),
                },
            )

            # Genre breakdown
            st.subheader("🎭 Genre Breakdown")
            all_genres = recs["Genres"].str.split("|").explode()
            genre_counts = all_genres.value_counts()
            st.bar_chart(genre_counts)

    else:
        st.info("👆 Enter a movie title above to get personalized recommendations!")

        # Show random sample to help user get started
        st.subheader("🎲 Sample Movies to Try")
        sample = movies.sample(10, random_state=42)["title"].tolist()
        cols = st.columns(2)
        for i, title in enumerate(sample):
            cols[i % 2].write(f"🎬 {title}")
