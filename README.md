# Restaurant Recommender System 🍽️🔍

This repository contains a content-based Machine Learning recommendation system for restaurants. It uses TF-IDF (Term Frequency-Inverse Document Frequency) vectorization to suggest restaurants based on user preferences or similarity to other dining spots. The project features a FastAPI backend and a simple HTML frontend for user interaction.

## 📁 Project Structure

* **`task_2.ipynb`**: The main Jupyter Notebook detailing the data preprocessing, exploratory data analysis, and the creation of the TF-IDF recommendation engine.
* **`app.py`**: The FastAPI application script that loads the pre-trained models and serves the recommendation endpoints.
* **`index.html`**: A lightweight frontend interface designed to connect to the API and display restaurant recommendations to the user.
* **`restaurant_data.pkl`**: The processed dataset containing the core restaurant information used for making recommendations.
* **`tfidf_vectorizer.pkl`**: The saved Scikit-Learn TF-IDF vectorizer used to transform textual data (like cuisines or reviews) into numerical vectors.
* **`tfidf_matrix.pkl`**: The pre-computed TF-IDF matrix used to rapidly calculate cosine similarity between different restaurants.
* **`requirements.txt`**: The list of Python dependencies required to run the backend server.

## 🛠️ Technologies Used

* **Backend Framework**: FastAPI, Uvicorn
* **Machine Learning**: Scikit-Learn (TF-IDF Vectorization, Cosine Similarity)
* **Data Processing**: Pandas, NumPy
* **Frontend**: HTML/CSS/JavaScript

## 🚀 How to Run the Application Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/tusharpradhan1801-lang/Restaurant-Recommender.git](https://github.com/tusharpradhan1801-lang/Restaurant-Recommender.git)
   cd Restaurant-Recommender
