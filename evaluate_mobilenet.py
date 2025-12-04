import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# Paths
DATASET_DIR = r"C:\Users\Padmesh K\imageclassification\dataset\train"
CLASSIFIER_PATH = "svm_classifier.joblib"
CLASS_NAMES_PATH = "class_names.json"

IMG_SIZE = 224
BATCH_SIZE = 8

# Load class names and classifier
with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

svm_clf = joblib.load(CLASSIFIER_PATH)
print("✅ Classifier loaded.")

# Build embedding model
base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
x = base_model.output
x = GlobalAveragePooling2D()(x)
embedding_model = Model(inputs=base_model.input, outputs=x)
for layer in base_model.layers:
    layer.trainable = False
print("✅ Embedding model ready.")

# Data generator (no augmentation)
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

val_generator = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# Extract embeddings for validation set
embeddings = []
labels = []

for i in range(len(val_generator)):
    imgs, labs = val_generator[i]
    emb = embedding_model.predict(imgs, verbose=0)
    embeddings.append(emb)
    labels.append(np.argmax(labs, axis=1))

embeddings = np.vstack(embeddings)
labels = np.hstack(labels)

# Predict using SVM
y_pred = svm_clf.predict(embeddings)
y_true = labels

# Accuracy
acc = accuracy_score(y_true, y_pred)
print(f"\nAccuracy: {acc:.4f}")

# Classification report
report = classification_report(
    y_true, y_pred,
    target_names=[class_names[str(i)] for i in range(len(class_names))]
)
print("\nClassification Report:\n", report)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)
print("\nConfusion Matrix:\n", cm)

# --- Confusion Matrix Visualization ---
# --- Confusion Matrix Visualization ---
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=[class_names[str(i)] for i in range(len(class_names))],
            yticklabels=[class_names[str(i)] for i in range(len(class_names))])

plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("True Label", fontsize=12)
plt.title("Confusion Matrix", fontsize=14)
plt.tight_layout()
plt.show()
