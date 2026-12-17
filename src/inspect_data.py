import pandas as pd

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics.pairwise import cosine_similarity

path_way = Path(__file__).resolve().parents[1]

movies = pd.read_csv(path_way/"data/movies.csv")

credits = pd.read_csv(path_way/"data/credits.csv")

print("\n MOVIES" )

print(movies.head())

print(movies.shape)

print(movies.info())

print("\n CREDITS")

print(credits.head())

print(credits.shape)

print(credits.info())


print("\n MISSING VALUES IN MOVIES")
print(movies.isnull().sum())

print("\n MISSING VALUES IN CREDITS")
print(credits.isnull().sum())


print("\nkeyword")
print(movies["keywords"].head(10).to_string())

print("\n OVERVIEW")
print(movies["overview"].head(5).to_string())

print("\n GENRES")
print(movies["genres"].head(5).to_string())


movies = movies.merge(
    credits,
    left_on="id",
    right_on="movie_id"
)
print(movies.columns.to_list())

movies = movies.rename(columns={
   "title_x" : "title",
   "title_y" : "credits_title"

}

)


import json

def extract_names(text):
    items = json.loads(text)
    names = []
    for item in items:
        names.append(item["name"])

    return names


movies["genres"] = movies["genres"].apply(extract_names)


 

print(movies["keywords"][0])

movies["keywords"] = movies["keywords"].apply(extract_names)

print(movies[["title","genres","keywords"]].head())

print(credits["crew"][0])

def extract_director(text):
    people = json.loads(text)

    for person in people:
        if (person["job"]=="Director"):
            return person["name"] 

    return ""

movies["crew"] = movies["crew"].apply(extract_director)

print(movies[["title","crew"]].head())


def extract_cast (text):
    people = json.loads(text)
    names = []
    for person in people[:3]:
        names.append(person["name"])
    return names

movies["cast"] = movies["cast"].apply(extract_cast)

print(movies["cast"].head())

print(movies.shape)

print(movies.head())


 

print(movies[["title", "cast", "crew"]].head())

movies["overview"] = movies["overview"].fillna("")

print(movies["overview"].head())


movies["tags"] = (
    movies["genres"].apply(lambda x: " ".join(x))+" "+
    movies["keywords"].apply(lambda X: " ".join(X))+" "+
    movies["cast"].apply(lambda x : " ".join(x))+" "+
    movies["crew"]+ " "+
    movies["overview"]
)

tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

vectors = tfidf.fit_transform(movies["tags"])


similarity = cosine_similarity(vectors)

def recommend(movie):

    movie = movie.strip().lower()

    matching_movie = movies[movies["title"].str.lower() == movie]

    if matching_movie.empty:
        matching_movie= movies[movies["title"].str.lower().str.contains(movie,na= False)]

        if matching_movie.empty:
            print("MOVIE NOT FOUND")
            return

        print("DO YOU MEAN ON OF THEASE MOVIES")

        for title in matching_movie["title"].head(10):
            print(title)
        return

    movie_index = matching_movie.index[0]

    distances = similarity[movie_index]

    movie_list = sorted(list(enumerate(distances)),reverse=True,key = lambda x :x[1])

    for i in movie_list[1:6]:
        print(movies.iloc[i[0]].title,"--similarity--",round(i[1],3))


# movie_name = input("\nEnter a movie name: ")

recommend("abcxyz")

import joblib

joblib.dump(movies, "movies.pkl")
joblib.dump(similarity, "similarity.pkl")

print("Movie data saved successfully!")















# ============================================================
# 1. IMPORTING LIBRARIES
# ============================================================

from pathlib import Path
import pandas as pd
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 2. LOADING THE DATASETS
# ============================================================

# Get the main project folder
path_way = Path(__file__).resolve().parents[1]

# Load movies dataset
movies = pd.read_csv(path_way / "data" / "movies.csv")

# Load credits dataset
credits = pd.read_csv(path_way / "data" / "credits.csv")


# ============================================================
# 3. MERGING THE DATASETS
# ============================================================

# Merge movies and credits using their common movie ID
movies = movies.merge(
    credits,
    left_on="id",
    right_on="movie_id"
)

# Rename columns to avoid confusion
movies.rename(
    columns={
        "title_x": "title",
        "title_y": "credits_title"
    },
    inplace=True
)


# ============================================================
# 4. EXTRACTING GENRES AND KEYWORDS
# ============================================================

# Convert JSON strings into lists of names

def extract_names(text):

    items = json.loads(text)

    names = []

    for item in items:
        names.append(item["name"])

    return names


# Apply function to genres and keywords
movies["genres"] = movies["genres"].apply(extract_names)

movies["keywords"] = movies["keywords"].apply(extract_names)


# ============================================================
# 5. EXTRACTING TOP 3 CAST MEMBERS
# ============================================================

def extract_cast(text):

    people = json.loads(text)

    names = []

    for person in people[:3]:
        names.append(person["name"])

    return names


movies["cast"] = movies["cast"].apply(extract_cast)


# ============================================================
# 6. EXTRACTING DIRECTOR FROM CREW
# ============================================================

def extract_crew(text):

    people = json.loads(text)

    for person in people:

        if person["job"] == "Director":
            return person["name"]

    return ""


movies["crew"] = movies["crew"].apply(extract_crew)


# ============================================================
# 7. HANDLING MISSING VALUES
# ============================================================

movies["overview"] = movies["overview"].fillna("")


# ============================================================
# 8. CREATING COMBINED MOVIE TAGS
# ============================================================

# Combine genres, keywords, cast, director and overview

movies["tags"] = (

    movies["genres"].apply(lambda x: " ".join(x)) + " " +

    movies["keywords"].apply(lambda x: " ".join(x)) + " " +

    movies["cast"].apply(lambda x: " ".join(x)) + " " +

    movies["crew"] + " " +

    movies["overview"]

)


# ============================================================
# 9. TF-IDF VECTORIZATION
# ============================================================

# Convert movie text into numerical vectors

tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

vectors = tfidf.fit_transform(movies["tags"])


# ============================================================
# 10. COSINE SIMILARITY
# ============================================================

# Calculate similarity between every pair of movies

similarity = cosine_similarity(vectors)


# ============================================================
# 11. MOVIE RECOMMENDATION FUNCTION
# ============================================================

def recommend(movie):

    # Clean the user's input
    movie = movie.strip().lower()

    # Search for an exact movie title
    matching_movies = movies[
        movies["title"].str.lower() == movie
    ]

    # If exact match is not found
    if matching_movies.empty:

        # Search for partial matches
        matching_movies = movies[
            movies["title"].str.lower().str.contains(
                movie,
                na=False
            )
        ]

        # If no matching movie is found
        if matching_movies.empty:

            print("Movie not found!")
            return

        # Display matching movie suggestions
        print("Did you mean one of these movies?")

        for title in matching_movies["title"].head(10):
            print(title)

        return

    # Get the index of the selected movie
    movie_index = matching_movies.index[0]

    # Get similarity scores for the selected movie
    distances = similarity[movie_index]

    # Sort movies according to similarity scores
    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )

    # Display recommended movies
    print("\nRecommended Movies:\n")

    for i in movie_list[1:6]:

        print(
            movies.iloc[i[0]].title,
            "--SIMILARITY--",
            round(i[1], 3)
        )


# ============================================================
# 12. TESTING THE RECOMMENDATION SYSTEM
# ============================================================

if __name__ == "__main__":

    recommend("Avatar")