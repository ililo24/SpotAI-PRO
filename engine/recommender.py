import joblib
import os
import pandas as pd
from sqlalchemy.orm import Session
from data.models import Track, MLPrediction
from datetime import datetime

class HybridRecommender:
    def __init__(self, db: Session, user_id: str):
        self.db = db
        self.user_id = user_id
        self.model = self._load_latest_model()

    def _load_latest_model(self):
        model_dir = "spotify-ai-system/engine/models/"
        models = [f for f in os.listdir(model_dir) if f.startswith(f"user_{self.user_id}")]
        if not models:
            return None
        latest_model = sorted(models)[-1]
        return joblib.load(os.path.join(model_dir, latest_model))

    def apply_contextual_bias(self, df: pd.DataFrame, mood: str, weather: str):
        """
        Adjusts scores based on user context.
        Moods: Happy, Sad, Energetic, Chill
        Weather: Sunny, Rainy, Snowy, Cloudy
        """
        # Default weights
        df['context_weight'] = 1.0

        if mood == "Happy":
            df.loc[df['valence'] > 0.7, 'context_weight'] *= 1.2
        elif mood == "Sad":
            df.loc[df['valence'] < 0.3, 'context_weight'] *= 1.3
        elif mood == "Energetic":
            df.loc[df['energy'] > 0.7, 'context_weight'] *= 1.2
        elif mood == "Chill":
            df.loc[df['energy'] < 0.4, 'context_weight'] *= 1.2

        if weather == "Rainy":
            df.loc[df['acousticness'] > 0.6, 'context_weight'] *= 1.2
        elif weather == "Sunny":
            df.loc[df['danceability'] > 0.6, 'context_weight'] *= 1.1

        return df

    def recommend(self, mood: str, weather: str, limit=20):
        # 1. Fetch Candidates (Tracks the user hasn't skipped too much of)
        # For now, we pull all tracks from the DB (In production, we'd use a vector search)
        tracks = self.db.query(Track).all()
        
        data = []
        for t in tracks:
            data.append({
                'track_id': t.track_id,
                'popularity': t.popularity,
                'danceability': t.danceability,
                'energy': t.energy,
                'key': t.key,
                'loudness': t.loudness,
                'mode': t.mode,
                'speechiness': t.speechiness,
                'acousticness': t.acousticness,
                'instrumentalness': t.instrumentalness,
                'liveness': t.liveness,
                'valence': t.valence,
                'tempo': t.tempo,
                'time_signature': t.time_signature,
                'hour': datetime.now().hour,
                'day_of_week': datetime.now().weekday(),
                'month': datetime.now().month,
                'is_weekend': int(datetime.now().weekday() >= 5)
            })
        
        df_candidates = pd.DataFrame(data)
        
        if self.model:
            # Predict preference score using RandomForest
            features = [
                'popularity', 'danceability', 'energy', 'key', 'loudness', 'mode', 
                'speechiness', 'acousticness', 'instrumentalness', 'liveness', 
                'valence', 'tempo', 'time_signature', 'hour', 'day_of_week', 'month', 'is_weekend'
            ]
            df_candidates['base_score'] = self.model.predict(df_candidates[features])
        else:
            # Fallback to popularity if no model is trained
            df_candidates['base_score'] = df_candidates['popularity'] / 100.0

        # 2. Apply Contextual Bias
        df_candidates = self.apply_contextual_bias(df_candidates, mood, weather)
        
        # 3. Final Score
        df_candidates['final_score'] = df_candidates['base_score'] * df_candidates['context_weight']
        
        # Sort and return top recommendations
        top_tracks = df_candidates.sort_values(by='final_score', ascending=False).head(limit)
        
        return top_tracks[['track_id', 'final_score']].to_dict(orient='records')
