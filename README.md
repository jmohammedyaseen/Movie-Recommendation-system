# 🎬 Movie Recommendation System

A Content-Based Movie Recommendation System built using Python and Machine Learning. The project recommends movies based on similarities in their genres, keywords, cast, directors, and descriptions.

## 🎯 Project Objective

The goal is to build a system that recommends movies similar to a movie selected by the user.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorization
- Cosine Similarity

## 📂 Project Structure

```text
013_movies_recommendation_system/
│
├── data/
│   ├── movies.csv
│   └── credits.csv
│
├── src/
│   └── inspect_data.py
│
├── notebooks/
├── models/
├── main.py
├── requirements.txt
└── README.md
```

## 📊 Dataset

The project uses the TMDB 5000 Movie Dataset, containing movie information such as:

- Movie titles
- Genres
- Keywords
- Cast
- Crew
- Movie overviews

## ⚙️ Machine Learning Approach

1. Load and inspect the datasets.
2. Clean and preprocess movie information.
3. Extract genres, keywords, cast, and directors.
4. Combine movie information into a single text feature.
5. Convert text into numerical vectors using TF-IDF.
6. Calculate movie similarities using Cosine Similarity.
7. Recommend movies based on similarity scores.

## 🚀 Project Status

Currently in development.

## 👨‍💻 Author

Mohammed Yaseen

GitHub: [@jmohammedyaseen](https://github.com/jmohammedyaseen)