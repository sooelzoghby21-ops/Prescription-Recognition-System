/**
 * Prediction Model for MongoDB
 */
const mongoose = require("mongoose");

const predictionSchema = new mongoose.Schema(
  {
    imageName: {
      type: String,
      required: true,
    },
    predictedMedicine: {
      type: String,
      required: true,
    },
    confidence: {
      type: Number,
      required: true,
      min: 0,
      max: 1,
    },
    topPredictions: [
      {
        label: {
          type: String,
          required: true,
        },
        confidence: {
          type: Number,
          required: true,
        },
      },
    ],
    timestamp: {
      type: Date,
      default: Date.now,
    },
    ipAddress: {
      type: String,
      default: "",
    },
  },
  {
    timestamps: true, // Adds createdAt and updatedAt automatically
  }
);

// Index for faster queries
predictionSchema.index({ timestamp: -1 });
predictionSchema.index({ predictedMedicine: 1 });

const Prediction = mongoose.model("Prediction", predictionSchema);

module.exports = Prediction;
