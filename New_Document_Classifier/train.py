import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, models, optimizers
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# --- 1. SETUP PATHS ---
# Uses relative path assuming script is next to "DOC DATASET"
BASE_DIR = os.path.join(os.getcwd(), 'DOC DATASET')

print(f"Looking for data in: {BASE_DIR}")
if not os.path.exists(BASE_DIR):
    raise ValueError("Could not find 'DOC DATASET'. Make sure the folder is in the same directory as this script.")

# --- 2. CONFIGURATION ---
BATCH_SIZE = 32
IMG_SIZE = (224, 224) 

# --- 3. LOAD DATA (Auto-Split 80/20) ---
print("Loading Training Data...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    BASE_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

print("Loading Validation Data...")
val_ds = tf.keras.utils.image_dataset_from_directory(
    BASE_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
print(f"Classes found: {class_names}")

# Optimize performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# --- 4. BUILD MODEL (EfficientNetB0) ---
# Define augmentation layers to run on the GPU during training
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
])

def build_model(num_classes):
    inputs = layers.Input(shape=(224, 224, 3))
    
    # 1. Apply Augmentation immediately
    x = data_augmentation(inputs)
    
    # 2. Load Base Model (EfficientNetB0)
    base_model = EfficientNetB0(include_top=False, input_tensor=x, weights="imagenet")
    
    # 3. Fine-Tuning Strategy: Unfreeze the top 20 layers
    # This allows the model to learn specific text/logo features of Indian IDs
    base_model.trainable = True
    for layer in base_model.layers[:-20]:
        layer.trainable = False

    # 4. Rebuild Top Layers
    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x) # Increased Dropout (0.3) to reduce overfitting
    
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="EfficientNet_Augmented")
    
    # 5. Compile with LOWER Learning Rate (Important for fine-tuning)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-4), # Reduced to 1e-4
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model
model = build_model(num_classes=len(class_names))

# --- 5. TRAIN ---
print("\nStarting Training...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10, # Adjust depending on your PC speed
    callbacks=[
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
    ]
)

# --- 6. EVALUATE ---
print("\n--- Final Evaluation ---")
val_loss, val_acc = model.evaluate(val_ds)
print(f"Validation Accuracy: {val_acc*100:.2f}%")

# Create Confusion Matrix
y_true = []
y_pred = []

print("Generating detailed report...")
for images, labels in val_ds:
    preds = model.predict(images, verbose=0)
    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(preds, axis=1))

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

# Save the model locally
model.save('id_card_classifier.keras')
print("Model saved as 'id_card_classifier.keras'")