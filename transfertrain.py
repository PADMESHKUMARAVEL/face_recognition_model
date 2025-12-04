import os
import json
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model

# ========================
# STEP 1: Dataset Setup
# ========================
dataset_dir = r"C:\Users\Padmesh K\imageclassification\dataset\train"

img_size = (224, 224)
batch_size = 16
epochs = 30

# ========================
# STEP 2: Data Augmentation
# ========================
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.3,
    brightness_range=[0.6, 1.4],
    horizontal_flip=True,
    fill_mode="nearest",
    validation_split=0.2
)

train_gen = datagen.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    subset="training"
)

val_gen = datagen.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    subset="validation"
)

# Save class labels
class_names = list(train_gen.class_indices.keys())
with open("class_names.json", "w") as f:
    json.dump(class_names, f)
print("✅ Class names saved:", class_names)

# ========================
# STEP 3: Transfer Learning (EfficientNet)
# ========================
base_model = tf.keras.applications.EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
out = Dense(train_gen.num_classes, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=out)

# Freeze base model initially
for layer in base_model.layers:
    layer.trainable = False

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

# ========================
# STEP 4: Train (frozen base)
# ========================
print("✅ Training top layers...")
history = model.fit(train_gen, validation_data=val_gen, epochs=10)

# ========================
# STEP 5: Fine-tune deeper layers
# ========================
for layer in base_model.layers[-30:]:  # unfreeze last 30 layers
    layer.trainable = True

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

print("✅ Fine-tuning model...")
history_finetune = model.fit(train_gen, validation_data=val_gen, epochs=epochs)

# ========================
# STEP 6: Save Model
# ========================
model.save("face_recognition_efficientnet.h5")
print("✅ Model saved as face_recognition_efficientnet.h5")
