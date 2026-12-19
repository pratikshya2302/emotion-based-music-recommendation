from flask import Flask, render_template, request, jsonify, send_file
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import os
import pymysql
import io
import random
from werkzeug.utils import secure_filename

app = Flask(__name__)
model = load_model("trained_model/emotion_model.h5")

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/home')
def home():
    return render_template('home.html')


@app.route('/upload')
def upload_ui():
    return render_template('upload_song.html')


@app.route('/upload-song', methods=['POST'])
def upload_song():
    emotion = request.form['emotion']
    file = request.files['song']
    if file:
        blob = file.read()
        conn = pymysql.connect(host='localhost', user='root', password='', db='emotionmusic')
        cur = conn.cursor()
        cur.execute("INSERT INTO music_history (emotion, song) VALUES (%s, %s)", (emotion, blob))
        conn.commit()
        conn.close()
        return "Song uploaded successfully!"
    return "Upload failed."


@app.route('/detect-image', methods=['POST'])
def detect_image():
    image_file = request.files['image']
    file_bytes = np.frombuffer(image_file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)

    faces = face_cascade.detectMultiScale(img, 1.3, 5)
    emotion = "Neutral"
    if len(faces) > 0:
        for (x, y, w, h) in faces:
            roi = img[y:y+h, x:x+w]
            roi = cv2.resize(roi, (48, 48)) / 255.0
            roi = np.expand_dims(roi, axis=-1)
            roi = np.expand_dims(roi, axis=0)
            pred = model.predict(roi)
            emotion = emotion_labels[np.argmax(pred)]
            break

    conn = pymysql.connect(host='localhost', user='root', password='', db='emotionmusic')
    cur = conn.cursor()
    cur.execute("SELECT id FROM music_history WHERE emotion=%s", (emotion,))
    rows = cur.fetchall()
    conn.close()

    song_list = [{"id": row[0]} for row in rows]
    return jsonify({
        "emotion": emotion,
        "song_list": song_list
    })


@app.route('/song/<int:song_id>')
def serve_song(song_id):
    conn = pymysql.connect(host='localhost', user='root', password='', db='emotionmusic')
    cur = conn.cursor()
    cur.execute("SELECT song FROM music_history WHERE id=%s", (song_id,))
    row = cur.fetchone()
    conn.close()
    if row:
        return send_file(io.BytesIO(row[0]), mimetype='audio/mp3')
    return "No song found", 404

if __name__ == '__main__':
    app.run(debug=True)
