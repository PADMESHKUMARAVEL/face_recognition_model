import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Load class names
with open("class_names.json", "r") as f:
    class_names = json.load(f)

# Dataset path
dataset_dir = "C:\\Users\\Padmesh K\\imageclassification\\dataset\\train"
img_size = (224, 224)
batch_size = 32

# Load model
model = tf.keras.models.load_model("face_recognition_efficientnet.h5")
print("Model loaded.")

# Create data generator (same as training, but no augmentation)
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.0)  # No split, full dataset

train_gen = datagen.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    shuffle=False  # For consistent predictions to match true labels
)

# Evaluate the model on the training dataset
loss, accuracy = model.evaluate(train_gen)
print(f"Training loss: {loss:.4f}")
print(f"Training accuracy: {accuracy:.4f}")

# Get predictions and true labels for a few batches
y_true = train_gen.classes
y_pred_prob = model.predict(train_gen)
y_pred = np.argmax(y_pred_prob, axis=1)

# Classification report
print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

# Confusion matrix plot
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix - Training Data')
plt.show()
