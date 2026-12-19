import os
import random

emotion_playlist = {
    'Angry': 'music/angry',
    'Disgust': 'music/disgust',
    'Fear': 'music/fear',
    'Happy': 'music/happy',
    'Sad': 'music/sad',
    'Surprise': 'music/surprise',
    'Neutral': 'music/neutral'
}

def get_song(emotion):
    folder = emotion_playlist.get(emotion, 'music/neutral')
    songs = os.listdir(folder)
    return os.path.join(folder, random.choice(songs))
