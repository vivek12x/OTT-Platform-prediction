import streamlit as st
import pandas as pd
import joblib
import os

# Load model
MODEL_PATH = "models/ott_model.pkl"

# Load dataset for lookup
DATA_PATHS = {
    "Netflix": "data/Netflix.csv",
    "Amazon Prime": "data/amazon_prime_titles.csv",
    "Hotstar": "data/hotstar.csv",
    "Apple TV+": "data/apple.csv"
}


def load_combined_dataset():
    frames = []

    for platform, path in DATA_PATHS.items():
        df = pd.read_csv(path)
        df.columns = [c.strip().lower() for c in df.columns]

        # Standardize title column
        if "title" not in df.columns and "name" in df.columns:
            df = df.rename(columns={"name": "title"})

        if "listed_in" in df.columns and "genre" not in df.columns:
            df = df.rename(columns={"listed_in": "genre"})

        # Add missing columns
        needed_cols = ["title", "type", "director", "cast", "country",
                       "release_year", "rating", "duration", "genre", "description"]

        for col in needed_cols:
            if col not in df.columns:
                df[col] = "Unknown"

        df = df[needed_cols]
        df["platform"] = platform

        # Normalize title for search
        df["title"] = df["title"].astype(str).str.strip().str.lower()

        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def movie_lookup(df, movie_name):
    movie_name = movie_name.strip().lower()
    result = df[df["title"] == movie_name]

    if result.empty:
        return None
    return result.iloc[0]["platform"]


# Streamlit UI
st.set_page_config(page_title="OTT Platform Predictor", layout="centered")
st.title("🎬 OTT Platform Prediction System")

st.write("✅ **Two Modes:**")
st.write("1) Find already hosted OTT platform")
st.write("2) Predict future OTT platform")

# Load combined dataset
combined_df = load_combined_dataset()

# Load model
if not os.path.exists(MODEL_PATH):
    st.error("❌ Model not found! Train the model first using: python train_model.py")
    st.stop()

model = joblib.load(MODEL_PATH)

# ------------------- MODE 1: Lookup -------------------
st.header("🔎 Mode 1: Check Already Hosted Platform")

movie_name = st.text_input("Enter Movie Title:")

if st.button("Find OTT Platform"):
    if movie_name.strip() == "":
        st.warning("⚠️ Please enter a movie title.")
    else:
        platform_found = movie_lookup(combined_df, movie_name)

        if platform_found is None:
            st.error("❌ Movie not found in dataset. Try Prediction Mode below.")
        else:
            st.success(f"✅ Movie is available on: **{platform_found}**")

# ------------------- MODE 2: Prediction -------------------
st.header("🤖 Mode 2: Predict Future OTT Platform")

type_ = st.selectbox("Type", ["Movie", "TV Show", "Unknown"])
director = st.text_input("Director")
cast = st.text_input("Cast (comma separated)")
country = st.text_input("Country")
release_year = st.number_input("Release Year", min_value=1950, max_value=2035, value=2025)
rating = st.text_input("Rating (example: PG-13, TV-MA)")
duration = st.text_input("Duration (example: 120 min, 1 Season)")
genre = st.text_input("Genre (example: Drama, Comedy)")
description = st.text_area("Description")

if st.button("Predict OTT Platform"):
    input_data = pd.DataFrame([{
        "title": "unknown",         # not used heavily in model
        "type": type_,
        "director": director if director else "Unknown",
        "cast": cast if cast else "Unknown",
        "country": country if country else "Unknown",
        "release_year": release_year,
        "rating": rating if rating else "Unknown",
        "duration": duration if duration else "Unknown",
        "genre": genre if genre else "Unknown",
        "description": description if description else "Unknown"
    }])

    prediction = model.predict(input_data)[0]
    probs = model.predict_proba(input_data)[0]
    classes = model.classes_

    # Top 3
    top3_idx = probs.argsort()[-3:][::-1]

    st.success(f"✅ Predicted OTT Platform: **{prediction}**")

    st.write("📌 Top 3 Platform Probabilities:")
    for idx in top3_idx:
        st.write(f"- {classes[idx]} : {probs[idx]*100:.2f}%")
