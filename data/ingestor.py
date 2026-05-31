import json
import pandas as pd
from typing import List, Dict
from sqlalchemy.orm import Session
from .models import Track, StreamingHistory, Artist, User
from datetime import datetime

class DataIngestor:
    def __init__(self, db: Session):
        self.db = db

    @staticmethod
    def clean_id(track_name: str, artist_name: str) -> str:
        """Utility to create a consistent track_artist ID."""
        t = str(track_name).lower().strip()
        a = str(artist_name).lower().strip()
        # Remove special characters to increase match rate
        import re
        t = re.sub(r'[^a-z0-9]', '', t)
        a = re.sub(r'[^a-z0-9]', '', a)
        return f"{t}_{a}"

    def parse_spotify_json(self, file_path: str, user_id: str):
        """Parses the 'endsong.json' or 'StreamingHistory.json' files."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        streams_to_add = []
        for entry in data:
            # Different Spotify export versions use different keys
            track_name = entry.get('master_metadata_track_name') or entry.get('trackName')
            artist_name = entry.get('master_metadata_album_artist_name') or entry.get('artistName')
            ms_played = entry.get('ms_played') or entry.get('msPlayed')
            ts = entry.get('ts') or entry.get('endTime')
            
            if not track_name or not artist_name:
                continue

            # Check if artist exists, if not create placeholder
            artist = self.db.query(Artist).filter(Artist.name == artist_name).first()
            if not artist:
                artist = Artist(artist_id=f"temp_{self.clean_id('', artist_name)}", name=artist_name)
                self.db.add(artist)
                self.db.flush()

            # Check if track exists
            track_id = entry.get('spotify_track_uri') or f"local_{self.clean_id(track_name, artist_name)}"
            track = self.db.query(Track).filter(Track.track_id == track_id).first()
            if not track:
                track = Track(
                    track_id=track_id,
                    title=track_name,
                    primary_artist_id=artist.artist_id,
                    duration_ms=entry.get('duration_ms', 0)
                )
                self.db.add(track)
                self.db.flush()

            # Create stream record
            stream = StreamingHistory(
                user_id=user_id,
                track_id=track.track_id,
                played_at=pd.to_datetime(ts),
                ms_played=ms_played,
                skipped=entry.get('skipped', False)
            )
            streams_to_add.append(stream)
            
            if len(streams_to_add) >= 500:
                self.db.bulk_save_objects(streams_to_add)
                self.db.commit()
                streams_to_add = []

        if streams_to_add:
            self.db.bulk_save_objects(streams_to_add)
            self.db.commit()
        
        return len(data)

    def ingest_final_csv(self, csv_path: str, user_id: str):
        """Ingests the merged history + features CSV."""
        df = pd.read_csv(csv_path)
        
        artists_cache = {}
        tracks_cache = {}
        
        for _, row in df.iterrows():
            artist_name = str(row['master_metadata_album_artist_name'])
            track_name = str(row['master_metadata_track_name'])
            
            # 1. Ensure Artist
            if artist_name not in artists_cache:
                artist_id = f"temp_{self.clean_id('', artist_name)}"
                artist = self.db.query(Artist).filter(Artist.artist_id == artist_id).first()
                if not artist:
                    artist = Artist(artist_id=artist_id, name=artist_name)
                    self.db.add(artist)
                    self.db.flush()
                artists_cache[artist_name] = artist.artist_id
            
            artist_id = artists_cache[artist_name]

            # 2. Ensure Track
            track_key = (track_name, artist_name)
            if track_key not in tracks_cache:
                track_id = f"local_{self.clean_id(track_name, artist_name)}"
                track = self.db.query(Track).filter(Track.track_id == track_id).first()
                if not track:
                    track = Track(
                        track_id=track_id,
                        title=track_name,
                        primary_artist_id=artist_id,
                        duration_ms=int(row['duration_ms']),
                        popularity=int(row.get('popularity', 0)),
                        danceability=float(row.get('danceability', 0.5)),
                        energy=float(row.get('energy', 0.5)),
                        key=int(row.get('key', 0)),
                        loudness=float(row.get('loudness', -5)),
                        mode=int(row.get('mode', 1)),
                        speechiness=float(row.get('speechiness', 0.1)),
                        acousticness=float(row.get('acousticness', 0.1)),
                        instrumentalness=float(row.get('instrumentalness', 0)),
                        liveness=float(row.get('liveness', 0.1)),
                        valence=float(row.get('valence', 0.5)),
                        tempo=float(row.get('tempo', 120)),
                        time_signature=int(row.get('time_signature', 4))
                    )
                    self.db.add(track)
                    self.db.flush()
                tracks_cache[track_key] = track.track_id
            
            track_id = tracks_cache[track_key]

            # 3. Add Stream
            stream = StreamingHistory(
                user_id=user_id,
                track_id=track_id,
                played_at=pd.to_datetime(row['ts']).replace(tzinfo=None),
                ms_played=int(row['ms_played']),
                skipped=bool(row['skipped'])
            )
            self.db.add(stream)

        self.db.commit()
        return len(df)
