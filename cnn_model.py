import pathlib
import kagglehub
import tensorflow as tf
from tensorflow.keras import layers
import matplotlib.pyplot as plt

IMAGE_SIZE = (227, 227)
BATCH_SIZE = 32
DATASET_NAME = "arunrk7/surface-crack-detection"
LOCAL_DATA_DIR = "surface_crack_dataset" # A local folder to store the unzipped data

print(f"Downloading dataset '{DATASET_NAME}' from Kaggle...")
try:
    download_path_str = kagglehub.dataset_download(DATASET_NAME)
    download_path = pathlib.Path(download_path_str)
    print("Dataset downloaded successfully!")
except Exception as e:
    print(f"An error occurred during download: {e}")
    print("Please ensure your Kaggle API token (kaggle.json) is set up correctly.")
    print("See: https://www.kaggle.com/docs/api")
    exit() # Exit the script if download fails

print("\nLoading images into TensorFlow datasets...")

# Create the training dataset (80% of the data)
train_dataset = tf.keras.utils.image_dataset_from_directory(
    LOCAL_DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,  # Seed for reproducibility, so the split is always the same
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary'  # Labels will be 0 (for Negative) and 1 (for Positive)
)

# Create the validation dataset (the remaining 20%)
validation_dataset = tf.keras.utils.image_dataset_from_directory(
    LOCAL_DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary'
)

# Get the class names that TensorFlow automatically found
class_names = train_dataset.class_names
print("Classes found:", class_names)
# 'Negative' will be 0, and 'Positive' will be 1.

print("\nDisplaying a sample batch of images from the training set...")
plt.figure(figsize=(10, 10))
for images, labels in train_dataset.take(1): # Take one batch
    for i in range(9): # Display the first 9 images in the batch
        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        image_label = class_names[int(labels[i].numpy())]
        plt.title(f"Label: {image_label}")
        plt.axis("off")
plt.suptitle("Sample Images from the Training Dataset")
plt.show()

print("\nBuilding the CNN model...")

model = tf.keras.Sequential([
    # Input Layer: Rescale pixel values from [0, 255] to a more manageable [0, 1] range.
    layers.Rescaling(1./255, input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),

    # Block 1
    layers.Conv2D(32, (3, 3), activation='relu'), # 32 filters to find basic patterns
    layers.MaxPooling2D(), # Shrinks the image to focus on the most important features

    # Block 2
    layers.Conv2D(64, (3, 3), activation='relu'), # 64 filters to find more complex patterns
    layers.MaxPooling2D(),

    # Block 3
    layers.Conv2D(128, (3, 3), activation='relu'), # 128 filters for even more detail
    layers.MaxPooling2D(),

    # --- Classification Head ---
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

print("Compiling the model...")
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.BinaryCrossentropy(),
    metrics=['accuracy', tf.keras.metrics.AUC()]
)

model.summary()

print("\nStarting model training...")
EPOCHS = 100

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS
)
print("Training complete!")

print("Visualizing training history...")
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs_range = range(EPOCHS)

plt.figure(figsize=(14, 6))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.grid(True)
plt.show()