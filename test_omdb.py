import requests
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OMDB_API_KEY")

url = "https://www.omdbapi.com/"

params = {
    "apikey": api_key,
    "t": "Avatar"
}

response = requests.get(url, params=params)

data = response.json()

print(data["Title"])
print(data["Year"])
print(data["Poster"])