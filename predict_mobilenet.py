import cv2
import numpy as np
import os
import json
from tensorflow.keras.models import load_model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model
import joblib
from datetime import datetime
import mysql.connector  # ✅ for MySQL connection

# -----------------------------
# MySQL Database Config
# -----------------------------
DB_HOST = "localhost"
DB_USER = "root"        # change if different
DB_PASS = "root"  # set your MySQL root password
DB_NAME = "attendance"

# Connect to MySQL
conn = mysql.connector.connect(
    host=DB_HOST,
    user=DB_USER,
    password=DB_PASS,
    database=DB_NAME
)
cursor = conn.cursor()
print("✅ Connected to MySQL database.")

# -----------------------------
# Paths
# -----------------------------
MODEL_PATH = "face_embeddings_model.h5"   # optional if you want to save embedding_model
CLASSIFIER_PATH = "svm_classifier.joblib"
CLASS_NAMES_PATH = "class_names.json"

IMG_SIZE = 224

# -----------------------------
# Load class names and classifier
# -----------------------------
with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

svm_clf = joblib.load(CLASSIFIER_PATH)
print("✅ Classifier loaded.")

# -----------------------------
# Build embedding model
# -----------------------------
base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
x = base_model.output
x = GlobalAveragePooling2D()(x)
embedding_model = Model(inputs=base_model.input, outputs=x)
for layer in base_model.layers:
    layer.trainable = False
print("✅ Embedding model ready.")

# -----------------------------
# Webcam
# -----------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

print("\nPress 'c' to capture, 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    display_frame = frame.copy()
    cv2.putText(display_frame, "Press 'c' to capture", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(display_frame, "Press 'q' to quit", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imshow("Attendance", display_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        # Preprocess
        img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        x_input = np.expand_dims(img.astype("float32") / 255.0, axis=0)
        embedding = embedding_model.predict(x_input)

        # Predict
        probs = svm_clf.predict_proba(embedding)[0]
        idx = np.argmax(probs)
        confidence = probs[idx]
        name = class_names[str(idx)] if confidence > 0.5 else "Unknown"
        print(f"Recognized: {name} (Confidence: {confidence:.2f})")

        # Attendance DB Insert
        if name != "Unknown":
            now = datetime.now()
            sql = "INSERT INTO attendance (name, date, time, confidence) VALUES (%s, %s, %s, %s)"
            values = (name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), round(float(confidence), 4))
            cursor.execute(sql, values)
            conn.commit()
            print(f"✅ Attendance inserted into DB for {name}")

cap.release()
cv2.destroyAllWindows()
cursor.close()
conn.close()
print("Attendance system closed.")
