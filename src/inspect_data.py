from pathlib import Path

import pandas as pd

import json

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics.pairwise import cosine_similarity

import joblib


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
print("\n")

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
print("\n")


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
            
            

            return []

        return matching_movie["title"].head(6).to_list()


    movie_index =  matching_movie.index[0]

    distances = similarity[movie_index]

    movie_list = sorted(list(enumerate(distances)),reverse=True,key = lambda x : x[1])

    recommended_movies=[]

    for i in movie_list[1:6]:
        recommended_movies.append(movies.iloc[i[0]].title)

    return recommended_movies



if __name__ == "__main__":

    recommend("abc")
    recommend("sheru bhai")
    recommend("avatar")



joblib.dump(movies, pathway / "movies.pkl")
joblib.dump(similarity, pathway / "similarity.pkl")

print("Movie data saved successfully!")


 
