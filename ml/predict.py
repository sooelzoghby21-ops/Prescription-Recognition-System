"""
Prediction script for handwritten prescription recognition
"""
import os
import sys
import numpy as np
import cv2
import pickle
import tensorflow as tf
from tensorflow import keras

IMG_SIZE = (128, 128)

class PrescriptionPredictor:
    def __init__(self, model_path=None, label_encoder_path=None):
        """Initialize the predictor with model and label encoder"""
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        models_dir = os.path.join(base_dir, 'ml', 'models')
        
        if model_path is None:
            model_path = os.path.join(models_dir, 'prescription_model.h5')
        if label_encoder_path is None:
            label_encoder_path = os.path.join(models_dir, 'label_encoder.pkl')
        
        # Load model
        if os.path.exists(model_path):
            self.model = keras.models.load_model(model_path)
            # Don't print to avoid interfering with JSON output when used via API
        else:
            raise FileNotFoundError(f"Model not found at {model_path}. Please train the model first.")
        
        # Load label encoder
        if os.path.exists(label_encoder_path):
            with open(label_encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
            # Don't print to avoid interfering with JSON output when used via API
        else:
            raise FileNotFoundError(f"Label encoder not found at {label_encoder_path}")
    
    def preprocess_image(self, image_path):
        """Preprocess a single image for prediction"""
        try:
            # Read image
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"Could not read image: {image_path}")
            
            # Resize image
            img = cv2.resize(img, IMG_SIZE)
            
            # Normalize pixel values to [0, 1]
            img = img.astype('float32') / 255.0
            
            # Add channel and batch dimensions
            img = np.expand_dims(img, axis=-1)
            img = np.expand_dims(img, axis=0)
            
            return img
        except Exception as e:
            print(f"Error preprocessing image {image_path}: {e}")
            return None
    
    def predict(self, image_path):
        """Predict medicine name from image"""
        # Preprocess image
        img = self.preprocess_image(image_path)
        if img is None:
            return None, None
        
        # Make prediction
        predictions = self.model.predict(img, verbose=0)
        
        # Get top prediction
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        
        # Decode label
        predicted_label = self.label_encoder.inverse_transform([predicted_class_idx])[0]
        
        # Get top 3 predictions
        top_3_indices = np.argsort(predictions[0])[-3:][::-1]
        top_3_predictions = []
        for idx in top_3_indices:
            label = self.label_encoder.inverse_transform([idx])[0]
            conf = float(predictions[0][idx])
            top_3_predictions.append({'label': label, 'confidence': conf})
        
        return predicted_label, confidence, top_3_predictions

def main():
    """Test the predictor"""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        return
    
    image_path = sys.argv[1]
    
    predictor = PrescriptionPredictor()
    predicted_label, confidence, top_3 = predictor.predict(image_path)
    
    print(f"\nPredicted Medicine: {predicted_label}")
    print(f"Confidence: {confidence:.4f}")
    print("\nTop 3 Predictions:")
    for i, pred in enumerate(top_3, 1):
        print(f"{i}. {pred['label']}: {pred['confidence']:.4f}")

if __name__ == '__main__':
    main()

