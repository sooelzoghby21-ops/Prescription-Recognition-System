"""
CNN Model Training Script for Handwritten Prescription Recognition
"""
import os
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import cv2

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

# Configuration
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 50
NUM_CLASSES = None  # Will be determined from data

def load_and_preprocess_image(image_path, target_size=IMG_SIZE):
    """Load and preprocess a single image"""
    try:
        # Read image
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        # Resize image
        img = cv2.resize(img, target_size)
        
        # Normalize pixel values to [0, 1]
        img = img.astype('float32') / 255.0
        
        # Add channel dimension
        img = np.expand_dims(img, axis=-1)
        
        return img
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return None

def load_dataset(data_dir, labels_file, images_dir):
    """Load dataset from CSV and images"""
    labels_path = os.path.join(data_dir, labels_file)
    images_path = os.path.join(data_dir, images_dir)
    
    # Read labels CSV
    df = pd.read_csv(labels_path)
    
    images = []
    labels = []
    
    print(f"Loading dataset from {data_dir}...")
    for idx, row in df.iterrows():
        image_name = row['IMAGE']
        medicine_name = row['MEDICINE_NAME']
        
        image_path = os.path.join(images_path, image_name)
        
        if os.path.exists(image_path):
            img = load_and_preprocess_image(image_path)
            if img is not None:
                images.append(img)
                labels.append(medicine_name)
        
        if (idx + 1) % 500 == 0:
            print(f"Loaded {idx + 1}/{len(df)} images...")
    
    return np.array(images), np.array(labels)

def create_cnn_model(input_shape, num_classes):
    """Create a CNN model for image classification"""
    model = keras.Sequential([
        # First Convolutional Block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Second Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Third Convolutional Block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Fourth Convolutional Block
        layers.Conv2D(256, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Flatten and Dense Layers
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        
        # Output Layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def main():
    # Paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, 'Data')
    
    train_dir = os.path.join(data_dir, 'Training')
    val_dir = os.path.join(data_dir, 'Validation')
    test_dir = os.path.join(data_dir, 'Testing')
    
    # Load datasets
    print("=" * 50)
    print("Loading Training Data...")
    print("=" * 50)
    X_train, y_train = load_dataset(train_dir, 'training_labels.csv', 'training_words')
    
    print("\n" + "=" * 50)
    print("Loading Validation Data...")
    print("=" * 50)
    X_val, y_val = load_dataset(val_dir, 'validation_labels.csv', 'validation_words')
    
    print("\n" + "=" * 50)
    print("Loading Test Data...")
    print("=" * 50)
    X_test, y_test = load_dataset(test_dir, 'testing_labels.csv', 'testing_words')
    
    # Combine all data for label encoding
    all_labels = np.concatenate([y_train, y_val, y_test])
    
    # Encode labels
    label_encoder = LabelEncoder()
    label_encoder.fit(all_labels)
    
    y_train_encoded = label_encoder.transform(y_train)
    y_val_encoded = label_encoder.transform(y_val)
    y_test_encoded = label_encoder.transform(y_test)
    
    num_classes = len(label_encoder.classes_)
    print(f"\nNumber of classes: {num_classes}")
    print(f"Classes: {label_encoder.classes_}")
    
    # Save label encoder
    import pickle
    models_dir = os.path.join(base_dir, 'ml', 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    with open(os.path.join(models_dir, 'label_encoder.pkl'), 'wb') as f:
        pickle.dump(label_encoder, f)
    
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    
    # Create model
    input_shape = (IMG_SIZE[0], IMG_SIZE[1], 1)
    model = create_cnn_model(input_shape, num_classes)
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Print model summary
    print("\n" + "=" * 50)
    print("Model Architecture:")
    print("=" * 50)
    model.summary()
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            os.path.join(models_dir, 'best_model.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=0.00001
        )
    ]
    
    # Train model
    print("\n" + "=" * 50)
    print("Training Model...")
    print("=" * 50)
    
    history = model.fit(
        X_train, y_train_encoded,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val_encoded),
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate on test set
    print("\n" + "=" * 50)
    print("Evaluating on Test Set...")
    print("=" * 50)
    test_loss, test_accuracy = model.evaluate(X_test, y_test_encoded, verbose=1)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    
    # Save final model
    model.save(os.path.join(models_dir, 'prescription_model.h5'))
    print(f"\nModel saved to {os.path.join(models_dir, 'prescription_model.h5')}")
    
    # Save model in SavedModel format for TensorFlow.js conversion if needed
    try:
        model.export(os.path.join(models_dir, 'prescription_model_savedmodel'))
        print(f"Model saved in SavedModel format to {os.path.join(models_dir, 'prescription_model_savedmodel')}")
    except Exception as e:
        print(f"Note: SavedModel format not saved (optional): {e}")
    
    print("\n" + "=" * 50)
    print("Training Complete!")
    print("=" * 50)

if __name__ == '__main__':
    main()

