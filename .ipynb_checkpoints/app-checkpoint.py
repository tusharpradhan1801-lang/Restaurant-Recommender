from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from fastapi.middleware.cors import CORSMiddleware # 1. Import this

app = FastAPI(title="Restaurant Recommendation API")

# 2. Add this block to allow your UI to talk to your API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allows all origins
    allow_credentials=True,
    allow_methods=["*"], # Allows all methods (POST, GET, etc.)
    allow_headers=["*"], # Allows all headers
)

# 1. Load the saved data and models when the app starts
try:
    df = joblib.load('restaurant_data.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    vec_data = joblib.load('tfidf_matrix.pkl')
except Exception as e:
    print(f"Error loading files. Make sure .pkl files are in the same directory. {e}")

# 2. Define what the incoming request data should look like
class UserPreference(BaseModel):
    city: str
    cuisines: str
    rating: str
    price: str

# 3. Create the API Endpoint
@app.post("/recommend")
def get_recommendations(pref: UserPreference):
    try:
        # Combine preferences into a single string (matching your notebook logic)
        user_preference_text = f"{pref.city} {pref.cuisines} {pref.rating} {pref.price}"
        
        # Vectorize
        user_vec = vectorizer.transform([user_preference_text])
        
        # Calculate similarity
        sim_scores = cosine_similarity(user_vec, vec_data).flatten()
        
        # Get top 10 matches
        top_10_indices = sim_scores.argsort()[-10:][::-1]
        
        # Fetch the results
        top_restaurants = df.iloc[top_10_indices].copy()
        top_restaurants['Match Score'] = sim_scores[top_10_indices].round(3) # Rounding for cleaner output
        
        # Convert the dataframe result to a dictionary so FastAPI can return it as JSON
        result = top_restaurants.to_dict(orient="records")
        return {"recommendations": result}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def home():
    return {"message": "Welcome to the Restaurant Recommendation API! Send a POST request to /recommend."}