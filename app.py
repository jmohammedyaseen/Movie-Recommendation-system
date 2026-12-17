import streamlit as st

from pathlib import Path

import joblib

import sys

import requests
import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("OMDB_API_KEY")

pathway = Path(__file__).resolve().parent

movies = joblib.load(pathway/"movies.pkl")


similarity = joblib.load(pathway/"similarity.pkl")



sys.path.append(str(pathway/"src"))

from inspect_data import recommend
 
st.title("🎬 MOVIE RECOMMENDATION SYSTEM 🎬")

st.sidebar.title("About")

st.sidebar.write("Movie Recommendation System")

st.sidebar.write("This system recommends movies based on their content.")

st.sidebar.metric("Total Movies", len(movies))

st.sidebar.subheader("How it works")

st.sidebar.write("1. Movie details are converted into text tags.")

st.sidebar.write("2. TF-IDF converts text into numerical vectors.")

st.sidebar.write("3. Cosine Similarity finds movies with similar content.")

st.write("Find Movies Similar to your Favourites")

movie_name = st.selectbox(
    "Choose a movie:",
    movies["title"].sort_values().unique()
)
 
if st.button("Recommend Movies"):

    if movie_name:

        recommendations = recommend(movie_name)

        if recommendations:
            st.success("Here are your recommended movies!")
            st.subheader("Recommended Movies")

            for movie in recommendations:
                params = {
                 "apikey": api_key,
                    "t": movie
                    }

                response = requests.get(
                    "https://www.omdbapi.com/",
                        params=params
                        )

                data = response.json()

                poster = data.get("Poster")
                if poster and poster != "N/A":
                    st.image(poster, width=200)

                movie_details = movies[
                        movies["title"].str.lower() == movie.lower()
                        ]
                details = movie_details.iloc[0]

                if not movie_details.empty:
                    details = movie_details.iloc[0]

                    st.write("🎬", details["title"])
                    st.write("⭐ Rating:", details["vote_average"])
                    st.write("📝", details["overview"])
                    st.write("📅 Release date:", details["release_date"])

                    st.divider()

                   
            st.divider()
            st.caption("Built with Python, Pandas, Scikit-learn and Streamlit | Movie Recommendation System")

        else:
            st.error("MOVIE NOT FOUND .")

    else:
        print("ENTER A MOVIE NAME .")
