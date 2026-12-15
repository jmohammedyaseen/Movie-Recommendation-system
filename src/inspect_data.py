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

    matching_movies = movies[
        movies["title"].str.lower() == movie
    ]

    if matching_movies.empty:

        matching_movies = movies[
            movies["title"].str.lower().str.contains(movie, na=False)
        ]

        if matching_movies.empty:
            print("Movie not found!")
            return

        print("Did you mean one of these movies?")

        for title in matching_movies["title"].head(10):
            print(title)

        return

    movie_index = matching_movies.index[0]

    distances = similarity[movie_index]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )

    print("\nRecommended Movies:\n")

    for i in movie_list[1:6]:
        print(
            movies.iloc[i[0]].title,
            "--SIMILARITY--",
            round(i[1], 3)
        )


recommend("Avatar")


recommend("Avatar")

recommend("The Dark Knight")

print("\n\n")

recommend("batman")