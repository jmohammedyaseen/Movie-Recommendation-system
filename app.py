import pandas as pd
import joblib

# Load saved movie data
movies = joblib.load("movies.pkl")

# Load saved similarity matrix
similarity = joblib.load("similarity.pkl")

print("Movie recommendation system loaded successfully!")