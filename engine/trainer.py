import pandas as pd
import numpy as np
from sqlalchemy.orm import Session
from sqlalchemy import func
from data.models import StreamingHistory, Track
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import joblib
from datetime import datetime
import os

class ModelTrainer:
    def __init__(self, db: Session):
        self.db = db
        self.model_path = "spotify-ai-system/engine/models/"
        os.makedirs(self.model_path, exist_ok=True)

    def prepare_training_data(self, user_id: str):
        query = self.db.query(StreamingHistory, Track).join(
            Track, StreamingHistory.track_id == Track.track_id
        ).filter(StreamingHistory.user_id == user_id)
        
        data = []
        for stream, track in query.all():
            data.append({
                'ms_played': stream.ms_played,
                'duration_ms': track.duration_ms,
                'skipped': int(stream.skipped),
                'ts': stream.played_at,
                'popularity': track.popularity,
                'danceability': track.danceability,
                'energy': track.energy,
                'key': track.key,
                'loudness': track.loudness,
                'mode': track.mode,
                'speechiness': track.speechiness,
                'acousticness': track.acousticness,
                'instrumentalness': track.instrumentalness,
                'liveness': track.liveness,
                'valence': track.valence,
                'tempo': track.tempo,
                'time_signature': track.time_signature
            })
        
        df = pd.DataFrame(data)
        if df.empty:
            return None

        df['ts'] = pd.to_datetime(df['ts'])
        df['hour'] = df['ts'].dt.hour
        df['day_of_week'] = df['ts'].dt.dayofweek
        df['month'] = df['ts'].dt.month
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        df['completion_rate'] = (df['ms_played'] / df['duration_ms']).clip(0, 1.2) * 100
        df['preference_score'] = df['completion_rate'] * (1 - (df['skipped'] * 0.5))
        
        return df

    def train(self, user_id: str):
        df = self.prepare_training_data(user_id)
        if df is None or len(df) < 50:
            return None, "Insufficient data"

        num_features = [
            'popularity', 'danceability', 'energy', 'key', 'loudness', 'mode', 
            'speechiness', 'acousticness', 'instrumentalness', 'liveness', 
            'valence', 'tempo', 'time_signature', 'hour', 'day_of_week', 'month'
        ]
        cat_features = ['is_weekend']

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), num_features),
                ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
            ]
        )

        model = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', RandomForestRegressor(n_estimators=200, random_state=42))
        ])

        X = df[num_features + cat_features]
        y = df['preference_score']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)
        
        metrics = {"mae": mae, "rmse": rmse, "r2": r2}

        version = datetime.now().strftime("%Y%m%d_%H%M")
        model_name = f"user_{user_id}_{version}.pkl"
        joblib.dump(model, os.path.join(self.model_path, model_name))
        
        return model_name, metrics
