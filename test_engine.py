import os
import sys

# Add the current directory to path so imports work
sys.path.append(os.getcwd())

from data.database import init_db, SessionLocal
from data.ingestor import DataIngestor
from engine.trainer import ModelTrainer
from engine.recommender import HybridRecommender

def run_test():
    print("🚀 Starting SpotiAI-Pro Brain Test...")
    init_db()
    db = SessionLocal()
    
    user_id = "test_user_ililo"
    csv_path = "/home/ililo/spotify_ml_engine/df_final.csv"
    
    # 1. Ingest Data
    print(f"📥 Step 1: Ingesting data from {csv_path}...")
    ingestor = DataIngestor(db)
    # Just take a subset for the test speed
    count = ingestor.ingest_final_csv(csv_path, user_id)
    print(f"✅ Ingested {count} records.")
    
    # 2. Train Model
    print("🔥 Step 2: Training RandomForest model...")
    trainer = ModelTrainer(db)
    model_name, metrics = trainer.train(user_id)
    print(f"✅ Model trained: {model_name}")
    print(f"📊 Performance Metrics:")
    print(f"   MAE:  {metrics['mae']:.4f}")
    print(f"   RMSE: {metrics['rmse']:.4f}")
    print(f"   R²:   {metrics['r2']:.4f}")
    
    # 3. Generate Recommendations
    print("🎶 Step 3: Generating Context-Aware Recommendations...")
    recommender = HybridRecommender(db, user_id)
    
    print("\n--- [Vibe: Rainy Day & Chill Mood] ---")
    recs = recommender.recommend(mood="Chill", weather="Rainy", limit=5)
    for r in recs:
        print(f"Track: {r['track_id']} | Score: {r['final_score']:.2f}")

    print("\n--- [Vibe: Sunny Day & Energetic Mood] ---")
    recs = recommender.recommend(mood="Energetic", weather="Sunny", limit=5)
    for r in recs:
        print(f"Track: {r['track_id']} | Score: {r['final_score']:.2f}")
    
    db.close()
    print("\n🏁 Test Complete!")

if __name__ == "__main__":
    run_test()
