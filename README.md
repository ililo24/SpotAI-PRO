# 🎵 SpotiAI Pro: The Context-Aware Music Ecosystem

This is a comprehensive music recommendation system that combines:
1.  **User History Analysis:** Parse Spotify JSON exports.
2.  **Machine Learning:** Train a `RandomForestRegressor` on your personal listening behavior.
3.  **Contextual Logic:** Real-time playlist generation based on **Mood** and **Weather**.
4.  **Database Backbone:** SQL-backed storage for persistence.

## 🚀 Setup Instructions

### 1. Environment Variables
Create a `.env` file in the root directory:
```env
SPOTIPY_CLIENT_ID='your_id'
SPOTIPY_CLIENT_SECRET='your_secret'
SPOTIPY_REDIRECT_URI='http://localhost:8501'
DATABASE_URL='sqlite:///./spoti_ai.db'
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Application
```bash
streamlit run streamlit_app.py
```

## 🛠 Project Structure
- `app/`: Spotify Auth and API logic.
- `engine/`: The ML Brain (Trainer + Recommender).
- `data/`: SQL Models and Data Ingestors.
- `spoti_ai.db`: Local SQLite database (auto-generated).
