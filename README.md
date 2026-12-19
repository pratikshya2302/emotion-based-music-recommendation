# Emotion-Based Music Recommendation System

An end-to-end web application that detects a user's facial emotion and recommends matching music tracks backed by a relational SQL database.

## Features
- **Facial Emotion Detection:** Detects user mood from visual input using OpenCV and a trained deep learning model (TensorFlow).
- **Emotion-to-Music Mapping:** Maps predicted emotions to curated song categories via `music_mapping.py` and SQL queries.
- **Web Interface:** Clean HTML templates for the home page, main recommendation view, and song uploads (`app.py` + `templates/`).
- **Model Training Pipeline:** Includes `train_model.py` to retrain the emotion classification model on your own dataset.

## Tech Stack
- **Languages:** Python, SQL, HTML
- **Libraries & Frameworks:** Pandas, Scikit-learn, OpenCV, TensorFlow
- **Database:** SQL (`emotionmusic.sql`)

## Project Structure
```text
emotion-based-music-recommendation/
├── app.py                 # Main web application entry point
├── emotion_detect.py      # Facial emotion detection logic
├── music_mapping.py       # Maps detected emotions to music tracks
├── train_model.py         # Model training script
├── emotionmusic.sql       # Database schema and seed data
├── requirements.txt       # Python dependencies
├── templates/
│   ├── home.html          # Landing page
│   ├── index.html         # Emotion detection & recommendation view
│   └── upload_song.html   # Interface to add new tracks
├── .gitignore
└── README.md
