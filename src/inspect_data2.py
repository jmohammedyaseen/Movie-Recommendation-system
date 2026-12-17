from pathlib import Path

import pandas as pd

import json

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics.pairwise import cosine_similarity


pathway = Path(__file__).resolve().parents[1]

movies = pd.read_csv(pathway/"data/movies.csv")

credits = pd.read_csv(pathway/"data/credits.csv")



print("--------MOVIES--------")

print("\n")
print(movies.shape)

print("\n")
print(movies.head())

print("\n")
movies.info()

print("\n")
print("---------CREDITS-----------")

print("\n")
print(credits.shape)

print("\n")
print(credits.head())

print("\n")
credits.info()


movies = movies.merge(

    credits,
    left_on="id",
    right_on = "movie_id",
    
)


movies = movies.rename(columns=                 
    {
    "title_x":"title",
    "title_y":"credits_title"
    }
)

print("\n")

print("---------MISSING VALUES-----------")


print(movies.isnull().sum())

movies["overview"] = movies["overview"].fillna("")
print("\n")
print("OVERVIEW MISSING VALUES FILLED SUCCESSFULLY")

print("\n")

print("---------IMPORTANT FEATURES ----------")
print("\n")
print("------------keywords--------------")
print(movies.loc[0,"keywords"])
print("\n")

print("-----------GENRES--------")
print(movies.loc[0,"genres"])
print("\n")

print("-------------OVERVIEW---------")
print(movies.loc[0,"overview"])
print("\n")
 

print("------------CAST--------------")
print(movies["cast"].head())
print("\n")
 

print("----------------CREW----------------")
print(movies["crew"].head())
print("\n")


def extract_names(name):
    items = json.loads(name)

    names = []

    for name in items:
        names.append(name["name"])

    return names

movies["genres"] = movies["genres"].apply(extract_names)

movies["keywords"] = movies["keywords"].apply(extract_names)

print("\n")
print(" ---------TITLE ------------GENRES--------KEYWORDS---------")
print(movies[["title","genres","keywords",]].head())


def extract_director(crew):
    people = json.loads(crew)

    for person in people:
        if person["job"]=="Director":
            return(person["name"])

    return ""


movies["crew"] = movies["crew"].apply(extract_director)


def extract_cast(cast):

    name = json.loads(cast)
    names = []
    for people in name[:3]:
        names.append(people["name"])

    return names

movies["cast"] = movies["cast"].apply(extract_cast)
print("\n")

print("MOVIE TITLE, DIRECTOR AND CREW ")
print(movies[["title","crew","cast"]].head())


movies["tags"] = (
                  movies["keywords"].apply(lambda x: " ".join(x))+" "+
                  movies["genres"].apply(lambda x: " ".join(x))+" "+
                  movies["cast"].apply(lambda x: " ".join(x))+" "+
                  movies["overview"]+" "+
                  movies["crew"]

)

tfidf = TfidfVectorizer(max_features=500,
                        stop_words="english")

vectors = tfidf.fit_transform(movies["tags"])

similarity = cosine_similarity(vectors)

def recommend(movie):
    movie = movie.strip().lower()

    matching_movie = movies[movies["title"].str.lower()==movie]

    if matching_movie.empty:
        matching_movie =movies[movies["title"].str.lower().str.contains(movie,na=False)]


        if matching_movie.empty:
            print(movie,"MOVIE NOT FOUND")
            return

        print("DO U MEAN ONE OF THESE MOVIES")

        for suggestions in matching_movie["title"].head(6):

            print(suggestions)

        return


    movie_index =  matching_movie.index[0]

    distances = similarity[movie_index]

    movie_list = sorted(list(enumerate(distances)),reverse=True,key = lambda x : x[1])

    for i in movie_list[1:6]:
        print(movies.iloc[i[0]].title,"-----SIMILARITY-----",round(i[1],3))



recommend("abc")
print("\n")

recommend("sheru bhai")

print("\n")
recommend("avatar")

 
