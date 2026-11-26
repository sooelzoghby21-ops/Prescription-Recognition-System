# Prescription Recognition System

A full-stack web application for recognizing handwritten medicine names from images using a Convolutional Neural Network (CNN).

The system allows users to upload an image containing a handwritten medicine name and receive the predicted medicine label, confidence score, and top 3 predictions.

## Features

- CNN-based handwritten medicine name classification.
- Image upload and preview.
- Top 3 predictions with confidence scores.
- Responsive web interface.
- REST API built with Node.js and Express.js.
- Python-based machine learning prediction pipeline.
- MongoDB integration for storing prediction history.

## Technologies Used

**Machine Learning**
- Python
- TensorFlow / Keras
- CNN
- NumPy

**Backend**
- Node.js
- Express.js
- MongoDB
- Mongoose
- Multer

**Frontend**
- HTML
- CSS
- JavaScript

## Project Structure

```text
Prescription-Recognition-System/
├── backend/
│   ├── config/
│   │   └── database.js
│   ├── models/
│   │   └── Prediction.js
│   ├── uploads/
│   └── server_final.js
│
├── frontend/
│   └── public/
│       ├── index.html
│       ├── script.js
│       └── styles.css
│
├── ml/
│   ├── models/
│   │   ├── prescription_model.h5
│   │   └── label_encoder.pkl
│   ├── predict.py
│   ├── predict_api.py
│   └── train_model.py
│
├── Data/
│   ├── Training/
│   ├── Validation/
│   └── Testing/
│
├── .env.example
├── .gitignore
├── package.json
├── package-lock.json
├── requirements.txt
└── README.md
```

## Prerequisites

- Node.js and npm
- Python 3
- MongoDB (local installation or MongoDB Atlas)
- Git

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/sooelzoghby21-ops/Prescription-Recognition-System.git
cd Prescription-Recognition-System
```

### 2. Install Node.js Dependencies

```bash
npm install
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root directory using `.env.example` as a reference.

Configure your MongoDB connection:

```env
PORT=3000
MONGODB_URI=mongodb://localhost:27017/prescription_recognition
NODE_ENV=development
```

For MongoDB Atlas, replace the local connection string with your Atlas connection string.

### 5. Start MongoDB

Make sure your MongoDB service is running, or configure a valid MongoDB Atlas connection.

## Running the Application

### Start the Backend Server

From the project root, run:

```bash
node backend/server_final.js
```

The application will be available at:

```text
http://localhost:3000
```

### Use the Web Interface

1. Open the application in your browser.
2. Upload an image containing a handwritten medicine name.
3. Preview the uploaded image.
4. Request a prediction.
5. View the predicted medicine, confidence score, and top 3 predictions.

## Machine Learning Model

The project uses a Convolutional Neural Network (CNN) for image classification.

The model includes:

- Four convolutional blocks.
- Batch Normalization.
- Max Pooling.
- Dropout for regularization.
- Fully connected Dense layers.
- Softmax output layer.

### Image Preprocessing

- Convert images to grayscale.
- Resize images to 128 × 128 pixels.
- Normalize pixel values.
- Use the trained model to predict the medicine class.

### Model Files

- `prescription_model.h5`: Trained CNN model used for prediction.
- `label_encoder.pkl`: Maps predicted class indices to medicine labels.

### Training

To train the model again using the available dataset:

```bash
python ml/train_model.py
```

The training script uses the Training, Validation, and Testing datasets and saves the trained model artifacts.

## API Endpoints

### GET `/api/health`

Checks whether the backend server is running.

### POST `/api/predict-v2`

Accepts an uploaded image and returns the prediction results.

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Image field: `image`

**Response example:**

```json
{
  "success": true,
  "prediction": "Aceta",
  "confidence": 0.95,
  "top_3": [
    { "label": "Aceta", "confidence": 0.95 },
    { "label": "Ace", "confidence": 0.03 },
    { "label": "Other", "confidence": 0.02 }
  ]
}
```

### GET `/api/predictions`

Retrieves previously stored prediction records.

## Database

MongoDB is used to store prediction records, including:

- Uploaded image name.
- Predicted medicine.
- Confidence score.
- Top 3 predictions.
- Timestamp.
- Additional prediction metadata.

## Notes

- The trained model files are included in the repository.
- The `best_model.h5` training checkpoint is excluded from version control.
- Uploaded files and environment secrets are excluded from Git.
- Python must be accessible from the system PATH.
- MongoDB must be configured before using database-dependent features.

## Disclaimer

This project is an educational machine learning application. Its predictions are not a substitute for professional medical interpretation or verification.

## License

ISC