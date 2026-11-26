"""
API wrapper for prediction - outputs JSON for Node.js integration
"""
import sys
import json
from predict import PrescriptionPredictor

def main():
    if len(sys.argv) < 2:
        result = {
            'error': 'No image path provided',
            'success': False
        }
        print(json.dumps(result))
        return
    
    image_path = sys.argv[1]
    
    try:
        predictor = PrescriptionPredictor()
        predicted_label, confidence, top_3 = predictor.predict(image_path)
        
        if predicted_label is None:
            result = {
                'error': 'Failed to process image',
                'success': False
            }
        else:
            result = {
                'success': True,
                'prediction': predicted_label,
                'confidence': confidence,
                'top_3': top_3
            }
        
        print(json.dumps(result))
    except Exception as e:
        result = {
            'error': str(e),
            'success': False
        }
        print(json.dumps(result))

if __name__ == '__main__':
    main()

