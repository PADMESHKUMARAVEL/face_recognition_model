import os
import json
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib

# Paths
DATASET_DIR = r"C:\Users\Padmesh K\imageclassification\dataset\train"
CLASSIFIER_PATH = "svm_classifier.joblib"
CLASS_NAMES_PATH = "class_names.json"

IMG_SIZE = 224
BATCH_SIZE = 8

# -----------------------------
# 1️⃣ Data Generator + Augmentation
# -----------------------------
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

train_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=False   # 🚨 Important: keep order fixed
)

val_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# Save class names
class_names = {v: k for k, v in train_gen.class_indices.items()}
with open(CLASS_NAMES_PATH, "w") as f:
    json.dump(class_names, f)
print("✅ Class names saved:", class_names)

# -----------------------------
# 2️⃣ Feature Extractor (MobileNetV2)
# -----------------------------
base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE,3))
x = base_model.output
x = GlobalAveragePooling2D()(x)
embedding_model = Model(inputs=base_model.input, outputs=x)

# Freeze base model
for layer in base_model.layers:
    layer.trainable = False

# -----------------------------
# 3️⃣ Extract embeddings (vectorized)
# -----------------------------
def extract_embeddings(generator):
    embeddings = embedding_model.predict(generator, verbose=1)
    labels = generator.classes  # directly available
    return embeddings, labels

print("⚡ Extracting training embeddings...")
train_embeddings, train_labels = extract_embeddings(train_gen)

print("⚡ Extracting validation embeddings...")
val_embeddings, val_labels = extract_embeddings(val_gen)

# -----------------------------
# 4️⃣ Train SVM classifier with scaling
# -----------------------------
svm_clf = make_pipeline(StandardScaler(), SVC(kernel='linear', probability=True, class_weight='balanced'))
svm_clf.fit(train_embeddings, train_labels)
print("✅ SVM classifier trained.")

# Save classifier
joblib.dump(svm_clf, CLASSIFIER_PATH)
print(f"✅ Classifier saved as {CLASSIFIER_PATH}")
