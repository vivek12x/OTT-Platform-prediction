import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# -----------------------------
# STEP 1: Load + Add Platform
# -----------------------------
def load_and_label_data():
    netflix = pd.read_csv("data/Netflix.csv")
    prime = pd.read_csv("data/amazon_prime_titles.csv")
    hotstar = pd.read_csv("data/hotstar.csv")
    apple = pd.read_csv("data/apple.csv")

    netflix["platform"] = "Netflix"
    prime["platform"] = "Amazon Prime"
    hotstar["platform"] = "Hotstar"
    apple["platform"] = "Apple TV+"

    return netflix, prime, hotstar, apple


# --------------------------------
# STEP 2: Standardize Column Names
# --------------------------------
def standardize_columns(df):
    # Convert all column names to lowercase for safety
    df.columns = [c.strip().lower() for c in df.columns]

    # Some datasets may have different column names
    # We map them into a common format
    rename_map = {
        "name": "title",
        "show_id": "id",
        "listed_in": "genre"
    }

    df = df.rename(columns=rename_map)

    # Required columns for our model
    required_cols = [
        "title", "type", "director", "cast",
        "country", "release_year", "rating",
        "duration", "genre", "description", "platform"
    ]

    # Add missing columns as "Unknown"
    for col in required_cols:
        if col not in df.columns:
            df[col] = "Unknown"

    # Keep only required columns
    df = df[required_cols]

    return df


# -----------------------------
# STEP 3: Clean Dataset
# -----------------------------
def clean_dataset(df):
    # Fill missing values
    df = df.fillna("Unknown")

    # Normalize title (for lookup)
    df["title"] = df["title"].astype(str).str.strip().str.lower()

    # Convert release_year to numeric
    df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce")
    df["release_year"] = df["release_year"].fillna(df["release_year"].median())

    return df


# -----------------------------
# STEP 4: Train Model
# -----------------------------
def train_model(final_df):
    # Features and Target
    X = final_df.drop(columns=["platform"])
    y = final_df["platform"]

    # Train-Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # We will use:
    # - TF-IDF for text columns
    # - OneHotEncoder for categorical columns
    # - release_year numeric directly

    text_features = ["description", "cast", "director", "genre"]
    cat_features = ["type", "country", "rating", "duration"]
    num_features = ["release_year"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("desc_tfidf", TfidfVectorizer(max_features=5000), "description"),
            ("cast_tfidf", TfidfVectorizer(max_features=3000), "cast"),
            ("dir_tfidf", TfidfVectorizer(max_features=2000), "director"),
            ("genre_tfidf", TfidfVectorizer(max_features=2000), "genre"),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
            ("num", "passthrough", num_features),
        ],
        remainder="drop"
    )

    model = LogisticRegression(max_iter=2000)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # Train
    pipeline.fit(X_train, y_train)

    # Test
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print("\n✅ Model Training Completed!")
    print(f"✅ Accuracy: {acc:.4f}\n")

    print("✅ Classification Report:\n")
    print(classification_report(y_test, y_pred))

    return pipeline


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    print("🔄 Loading datasets...")
    netflix, prime, hotstar, apple = load_and_label_data()

    print("🔄 Standardizing datasets...")
    netflix = standardize_columns(netflix)
    prime = standardize_columns(prime)
    hotstar = standardize_columns(hotstar)
    apple = standardize_columns(apple)

    print("🔄 Merging datasets...")
    final_df = pd.concat([netflix, prime, hotstar, apple], ignore_index=True)

    print("🔄 Cleaning dataset...")
    final_df = clean_dataset(final_df)

    print(f"✅ Final dataset size: {final_df.shape}")

    print("🔄 Training model...")
    pipeline = train_model(final_df)

    # Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, "models/ott_model.pkl")

    print("\n✅ Model saved as: models/ott_model.pkl")
