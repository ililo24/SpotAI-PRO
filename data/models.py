from sqlalchemy import Column, String, Integer, Float, Boolean, DateTime, ForeignKey, CheckConstraint, Table
from sqlalchemy.orm import relationship, declarative_base
from datetime import datetime

Base = declarative_base()

# Many-to-Many relationship table for Track-Genres
track_genres = Table(
    'track_genres', Base.metadata,
    Column('track_id', String(100), ForeignKey('tracks.track_id', ondelete='CASCADE'), primary_key=True),
    Column('genre_id', Integer, ForeignKey('genres.genre_id', ondelete='CASCADE'), primary_key=True)
)

class User(Base):
    __tablename__ = 'users'
    user_id = Column(String(100), primary_key=True)
    display_name = Column(String(255), nullable=False)
    email = Column(String(255), unique=True)
    is_premium = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)

class Artist(Base):
    __tablename__ = 'artists'
    artist_id = Column(String(100), primary_key=True)
    name = Column(String(255), nullable=False)
    followers_count = Column(Integer, default=0)

class Genre(Base):
    __tablename__ = 'genres'
    genre_id = Column(Integer, primary_key=True, autoincrement=True)
    genre_name = Column(String(100), nullable=False, unique=True)

class Track(Base):
    __tablename__ = 'tracks'
    track_id = Column(String(100), primary_key=True)
    title = Column(String(255), nullable=False)
    primary_artist_id = Column(String(100), ForeignKey('artists.artist_id'), nullable=False)
    duration_ms = Column(Integer, nullable=False)
    
    # Audio features
    tempo = Column(Float)
    danceability = Column(Float)
    energy = Column(Float)
    valence = Column(Float)
    acousticness = Column(Float)
    instrumentalness = Column(Float)
    speechiness = Column(Float)
    liveness = Column(Float)
    popularity = Column(Integer, default=0)
    key = Column(Integer)
    loudness = Column(Float)
    mode = Column(Integer)
    time_signature = Column(Integer)

    __table_args__ = (
        CheckConstraint('danceability >= 0.0 AND danceability <= 1.0'),
        CheckConstraint('energy >= 0.0 AND energy <= 1.0'),
    )

class StreamingHistory(Base):
    __tablename__ = 'raw_streaming_history'
    stream_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(100), ForeignKey('users.user_id'), nullable=False)
    track_id = Column(String(100), ForeignKey('tracks.track_id'), nullable=False)
    played_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    ms_played = Column(Integer, nullable=False)
    skipped = Column(Boolean, default=False)

    __table_args__ = (
        CheckConstraint('ms_played >= 0'),
    )

class MLPrediction(Base):
    __tablename__ = 'ml_predictions'
    prediction_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(100), ForeignKey('users.user_id', ondelete='CASCADE'), nullable=False)
    track_id = Column(String(100), ForeignKey('tracks.track_id', ondelete='CASCADE'), nullable=False)
    predicted_engagement = Column(Float, nullable=False)
    model_version = Column(String(50), default='v1.0')
    predicted_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        CheckConstraint('predicted_engagement >= 0.0 AND predicted_engagement <= 100.0'),
    )

class Playlist(Base):
    __tablename__ = 'playlists'
    playlist_id = Column(String(100), primary_key=True)
    owner_id = Column(String(100), ForeignKey('users.user_id', ondelete='CASCADE'), nullable=False)
    name = Column(String(255), nullable=False)
    is_public = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)

class PlaylistTrack(Base):
    __tablename__ = 'playlist_tracks'
    playlist_id = Column(String(100), ForeignKey('playlists.playlist_id', ondelete='CASCADE'), primary_key=True)
    track_id = Column(String(100), ForeignKey('tracks.track_id', ondelete='CASCADE'), primary_key=True)
    added_at = Column(DateTime, default=datetime.utcnow)
