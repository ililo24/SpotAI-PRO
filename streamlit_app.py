import streamlit as st
import pandas as pd
import os
from data.database import init_db, SessionLocal
from data.ingestor import DataIngestor
from engine.trainer import ModelTrainer
from engine.recommender import HybridRecommender
from app.auth import get_spotify_client
from sqlalchemy.orm import Session

# Page Config
st.set_page_config(page_title="SpotiAI Pro", page_icon="🎵", layout="wide")

# Initialize DB
init_db()

def get_db_session():
    return SessionLocal()

# Sidebar: Auth and User Profile
st.sidebar.title("🎵 SpotiAI Pro")
if st.sidebar.button("Connect Spotify"):
    try:
        sp = get_spotify_client()
        user = sp.current_user()
        st.sidebar.success(f"Connected as {user['display_name']}")
        st.session_state['user_id'] = user['id']
        st.session_state['sp'] = sp
    except Exception as e:
        st.sidebar.error(f"Auth Error: {e}")

# Main Content
st.title("Your Personal Context-Aware DJ")

tab1, tab2, tab3 = st.tabs(["📊 Data Onboarding", "🧠 Brain Training", "🎶 Generate Vibe"])

with tab1:
    st.header("Upload Your Spotify History")
    st.info("Upload the 'endsong.json' files from your Spotify Privacy Export.")
    
    uploaded_file = st.file_uploader("Choose a JSON file", type='json')
    if uploaded_file and 'user_id' in st.session_state:
        if st.button("Process & Ingest"):
            # Save temp file
            temp_path = f"temp_{uploaded_file.name}"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            db = get_db_session()
            ingestor = DataIngestor(db)
            count = ingestor.parse_spotify_json(temp_path, st.session_state['user_id'])
            db.close()
            os.remove(temp_path)
            st.success(f"Successfully ingested {count} stream records!")

with tab2:
    st.header("Train Your Personal Model")
    if 'user_id' in st.session_state:
        if st.button("🔥 Start Training (RandomForest)"):
            with st.spinner("Analyzing your listening patterns..."):
                db = get_db_session()
                trainer = ModelTrainer(db)
                model_name = trainer.train(st.session_state['user_id'])
                db.close()
                if ".pkl" in model_name:
                    st.success(f"Model Trained! Saved as {model_name}")
                else:
                    st.warning(model_name)
    else:
        st.warning("Please connect Spotify first to get your User ID.")

with tab3:
    st.header("Context-Aware Recommendation")
    
    col1, col2 = st.columns(2)
    with col1:
        mood = st.selectbox("Current Mood", ["Happy", "Sad", "Energetic", "Chill"])
    with col2:
        weather = st.selectbox("Current Weather", ["Sunny", "Rainy", "Cloudy", "Snowy"])
        
    if st.button("🚀 Generate My Playlist"):
        if 'user_id' in st.session_state:
            db = get_db_session()
            recommender = HybridRecommender(db, st.session_state['user_id'])
            recs = recommender.recommend(mood, weather)
            db.close()
            
            if recs:
                st.subheader(f"Top {len(recs)} Recommendations for a {mood} & {weather} Vibe")
                # In a real app, we'd fetch track names from the DB here
                st.table(recs)
                
                if st.button("💾 Sync to Spotify"):
                    st.info("Coming soon: Exporting to Spotify...")
            else:
                st.error("No tracks found in database. Please ingest data first!")
        else:
            st.warning("Please connect Spotify first.")
