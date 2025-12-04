import cv2
import numpy as np
import os
import csv
import json
from datetime import datetime
from tensorflow.keras.models import load_model
from keras_vggface.utils import preprocess_input

# Load trained model
model = load_model("face_recognition_vggface.h5")
print("Model loaded successfully.")

# Load class names
with open("class_names.json", "r") as f:
    class_names = json.load(f)
print("Class names loaded:", class_names)

# CSV path
attendance_file = r"C:\Users\Padmesh K\imageclassification\attendance.csv"

# Create CSV if it doesn't exist
if not os.path.exists(attendance_file):
    with open(attendance_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Date", "Time", "Confidence"])
    print(f"Created new CSV: {attendance_file}")

# Webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

print("\nPress 'c' to capture image, 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture image")
        break

    display_frame = frame.copy()
    cv2.putText(display_frame, "Press 'c' to capture", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(display_frame, "Press 'q' to quit", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Attendance System", display_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

    elif key == ord("c"):
        print("Capture pressed")

        # Preprocess captured frame
        img = cv2.resize(frame, (224, 224))
        x = np.expand_dims(img.astype("float32"), axis=0)
        x = preprocess_input(x)

        # Predict
        pred = model.predict(x, verbose=0)[0]
        confidence = float(np.max(pred))
        class_index = np.argmax(pred)
        name = class_names[str(class_index)] if confidence > 0.5 else "Unknown"
        print(f"Recognized: {name} with confidence: {confidence:.4f}")

        # Display result
        cv2.putText(frame, f"{name} ({confidence:.2f})", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Recognition Result", frame)

        # Confirm with user
        key2 = cv2.waitKey(0) & 0xFF
        if key2 == ord('y'):
            now = datetime.now()
            with open(attendance_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([name, now.strftime("%Y-%m-%d"),
                                now.strftime("%H:%M:%S"), f"{confidence:.4f}"])
            print(f"Attendance updated for {name}\n")
        elif key2 == ord('n'):
            print("Attendance not updated.\n")

cap.release()
cv2.destroyAllWindows()
