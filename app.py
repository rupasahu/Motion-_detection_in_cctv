from flask import Flask, render_template, request
import os
import cv2
import numpy as np
import joblib
import tensorflow as tf
import glob
from skimage.feature import hog
from tensorflow.keras.layers import Dense

app = Flask(__name__)

# =========================
# 🔧 FIX KERAS ERROR
# =========================
original_init = Dense.__init__

def new_init(self, *args, **kwargs):
    kwargs.pop("quantization_config", None)
    original_init(self, *args, **kwargs)

Dense.__init__ = new_init


# =========================
# LOAD MODELS
# =========================
svm = joblib.load("model/hybrid_motion_model.pkl")

cnn = tf.keras.models.load_model(
    "model/cnn_feature_extractor.keras",
    compile=False
)


# =========================
# FOLDERS
# =========================
UPLOAD_FOLDER = "uploads"
STATIC_FOLDER = "static"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)


# =========================
# FEATURE EXTRACTION
# =========================
def extract_features(frame):
    frame = cv2.resize(frame, (64, 64))
    img = frame.astype("float32") / 255.0

    # CNN features
    cnn_feat = cnn.predict(np.expand_dims(img, axis=0), verbose=0)
    cnn_feat = cnn_feat.flatten()

    # HOG features
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hog_feat = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        feature_vector=True
    )

    features = np.hstack((cnn_feat, hog_feat))
    return features


# =========================
# MOTION DETECTION + BOUNDING BOX
# =========================
def detect_motion(video_path):
    cap = cv2.VideoCapture(video_path)

    prev_gray = None
    frame_count = 0
    frames = []

    # Clear old frames
    for f in glob.glob("static/frame_*.jpg"):
        os.remove(f)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        small = cv2.resize(frame, (64, 64))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        motion_detected = False

        # =========================
        # FRAME DIFFERENCE
        # =========================
        if prev_gray is not None:
            diff = cv2.absdiff(prev_gray, gray)
            _, thresh = cv2.threshold(diff, 15, 255, cv2.THRESH_BINARY)

            contours, _ = cv2.findContours(
                thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            for c in contours:
                if cv2.contourArea(c) > 200:   # 🔥 sensitive
                    motion_detected = True

                    x, y, w, h = cv2.boundingRect(c)

                    # Scale to original frame
                    sx = frame.shape[1] / 64
                    sy = frame.shape[0] / 64

                    # ✅ DRAW BOUNDING BOX
                    cv2.rectangle(
                        frame,
                        (int(x * sx), int(y * sy)),
                        (int((x + w) * sx), int((y + h) * sy)),
                        (0, 255, 0),
                        2
                    )

        prev_gray = gray

        # =========================
        # ML + MOTION COMBINED
        # =========================
        if frame_count % 5 == 0:
            feat = extract_features(frame)
            feat = np.array(feat).reshape(1, -1)

            pred = svm.predict(feat)[0]

            print("Prediction:", pred)

            # ✅ SAVE FRAME WITH BOX
            if pred == 1 or motion_detected:
                filename = f"static/frame_{frame_count}.jpg"
                cv2.imwrite(filename, frame)

                frames.append("/" + filename.replace("\\", "/"))

        frame_count += 1

    cap.release()
    return frames


# =========================
# ROUTES
# =========================
@app.route("/", methods=["GET", "POST"])
def index():
    result = ""
    frames = []

    if request.method == "POST":
        file = request.files["video"]

        if file.filename != "":
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            frames = detect_motion(filepath)

            result = "Motion Detected" if len(frames) > 0 else "No Motion"

    return render_template("index.html", result=result, frames=frames)


# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=True)