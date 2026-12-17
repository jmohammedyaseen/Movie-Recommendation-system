# 🎬 Movie Recommendation System

A content-based Movie Recommendation System built using Python and Machine Learning. It recommends movies similar to a user's selected movie by analyzing genres, keywords, cast, director, and movie overviews.

The project also includes an interactive web application built with Streamlit.

## 📌 Project Overview

This project uses Natural Language Processing (NLP) techniques to understand movie content and identify similarities between movies.

Users can select a movie from a dropdown menu and receive five similar movie recommendations, along with their ratings, release dates, and descriptions.

## 🚀 Features

- Content-based movie recommendations.
- Interactive Streamlit web application.
- Movie selection dropdown.
- Five similar movie recommendations.
- Movie ratings and release dates.
- Movie descriptions and overviews.
- Sidebar displaying dataset information.
- Explanation of the recommendation process.

## 📂 Dataset

**TMDB 5000 Movie Dataset**

The project uses two CSV files:

- `movies.csv`
- `credits.csv`

The dataset contains information about movie titles, genres, keywords, cast, crew, ratings, release dates, and overviews.

## 🧠 Machine Learning Techniques

### 1. Data Preprocessing
- Merged movie and credits datasets.
- Extracted genres and keywords from JSON data.
- Extracted directors and top cast members.
- Handled missing movie overviews.
- Combined movie information into a single text column called `tags`.

### 2. TF-IDF Vectorization

Used `TfidfVectorizer` to convert movie text into numerical vectors.

### 3. Cosine Similarity

Used cosine similarity to measure how similar movies are based on their content.

### 4. Recommendation System

The system calculates similarity scores, sorts movies by similarity, and returns the five most similar movies.

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- NumPy
- Streamlit
- Joblib

## 📁 Project Structure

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
├── app.py
├── movies.pkl
├── similarity.pkl
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/jmohammedyaseen/Movie-Recommendation-system.git
```

### 2. Navigate to the project folder

```bash
cd Movie-Recommendation-system
```

### 3. Install dependencies

```bash
pip install pandas scikit-learn numpy streamlit joblib
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 📊 How It Works

```text
Movie Dataset
      ↓
Data Preprocessing
      ↓
Feature Extraction
      ↓
Text Tag Creation
      ↓
TF-IDF Vectorization
      ↓
Cosine Similarity
      ↓
Movie Recommendations
      ↓
Streamlit Web Application
```

## 🎯 Learning Outcomes

Through this project, I learned:

- Data cleaning and preprocessing using Pandas.
- Working with JSON-formatted dataset columns.
- Feature extraction and text processing.
- TF-IDF vectorization.
- Cosine similarity.
- Content-based recommendation systems.
- Saving and loading ML objects using Joblib.
- Building interactive applications using Streamlit.

## 👨‍💻 Author

**Mohammed Yaseen**

GitHub: [@jmohammedyaseen](https://github.com/jmohammedyaseen)

