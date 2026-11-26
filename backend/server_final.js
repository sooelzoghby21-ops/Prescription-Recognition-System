/**
 * Express.js Server for Prescription Recognition System
 * FINAL WORKING VERSION
 */
require("dotenv").config();
const express = require("express");
const multer = require("multer");
const cors = require("cors");
const path = require("path");
const fs = require("fs");
const { spawn } = require("child_process");
const connectDB = require("./config/database");
const Prediction = require("./models/Prediction");

// Connect to MongoDB
connectDB();

const app = express();
const PORT = process.env.PORT || 3000;

// Middleware
app.use(cors());
app.use(express.json());
app.use(express.static(path.join(__dirname, "..", "frontend", "public")));

// Configure multer for file uploads
const storage = multer.diskStorage({
  destination: function (req, file, cb) {
    const uploadDir = path.join(__dirname, "uploads");
    if (!fs.existsSync(uploadDir)) {
      fs.mkdirSync(uploadDir, { recursive: true });
    }
    cb(null, uploadDir);
  },
  filename: function (req, file, cb) {
    cb(null, Date.now() + path.extname(file.originalname));
  },
});

const upload = multer({ storage });

// Health check endpoint
app.get("/api/health", (req, res) => {
  res.json({ status: "ok", message: "Server is running" });
});

// Main prediction endpoint
app.post("/api/predict-v2", upload.single("image"), async (req, res) => {
  console.log(`[${new Date().toISOString()}] ?? Received upload request`);

  if (!req.file) {
    return res.status(400).json({ error: "No image file provided" });
  }

  console.log(`?? File saved to: ${req.file.path}`);

  try {
    const imagePath = req.file.path;

    // Call Python ML script using spawn (more reliable than PythonShell)
    const pythonProcess = spawn("python", [
      "-u", // Unbuffered output
      path.join(__dirname, "../ml/predict_api.py"),
      imagePath,
    ]);

    let stdout = "";
    let stderr = "";

    pythonProcess.stdout.on("data", (data) => {
      stdout += data.toString();
      console.log("?? Python output:", data.toString().trim());
    });

    pythonProcess.stderr.on("data", (data) => {
      stderr += data.toString();
      // TensorFlow warnings go to stderr, but we can ignore them
    });

    // Wait for Python process to complete
    const exitCode = await new Promise((resolve, reject) => {
      pythonProcess.on("close", (code) => {
        console.log(`? Python process completed with code ${code}`);
        resolve(code);
      });

      pythonProcess.on("error", (err) => {
        console.error("? Python process error:", err);
        reject(err);
      });

      // Timeout after 30 seconds
      setTimeout(() => {
        pythonProcess.kill();
        reject(new Error("Python script timeout after 30 seconds"));
      }, 30000);
    });

    if (exitCode !== 0) {
      throw new Error(`Python script failed with exit code ${exitCode}: ${stderr}`);
    }

    // Parse the JSON response from Python
    const lines = stdout.trim().split("\n");
    let jsonResponse = null;

    // Find the JSON line (usually the last non-empty line)
    for (let i = lines.length - 1; i >= 0; i--) {
      const line = lines[i].trim();
      if (line) {
        try {
          jsonResponse = JSON.parse(line);
          break;
        } catch (e) {
          // Not a JSON line, continue searching
        }
      }
    }

    if (!jsonResponse) {
      throw new Error("No valid JSON response from Python script");
    }

    console.log(`?? Prediction: ${jsonResponse.prediction} (${(jsonResponse.confidence * 100).toFixed(2)}%)`);

    // Save to MongoDB with EXACT field names from your schema
    try {
      const prediction = new Prediction({
        imageName: req.file.originalname,                    // REQUIRED by schema
        predictedMedicine: jsonResponse.prediction,          // REQUIRED by schema
        confidence: jsonResponse.confidence,                 // REQUIRED by schema
        topPredictions: jsonResponse.top_3.map(item => ({   // Must match schema field name
          label: item.label,
          confidence: item.confidence
        })),
        ipAddress: req.ip || req.headers["x-forwarded-for"] || req.connection.remoteAddress,
      });

      await prediction.save();
      console.log("?? Successfully saved to database");
    } catch (dbError) {
      console.warn("?? Could not save to database:", dbError.message);
      // Continue - don't fail the request if database save fails
    }

    // Return response to frontend (frontend expects these field names)
    return res.json({
      success: true,
      prediction: jsonResponse.prediction,    // Frontend expects "prediction"
      confidence: jsonResponse.confidence,
      top_3: jsonResponse.top_3,              // Frontend expects "top_3"
      filename: req.file.filename,
      timestamp: new Date().toISOString(),
    });

  } catch (error) {
    console.error("? Error in prediction:", error.message);
    return res.status(500).json({
      success: false,
      error: error.message,
      message: "Failed to process image",
    });
  }
});

// Get all predictions (for history)
app.get("/api/predictions", async (req, res) => {
  try {
    const predictions = await Prediction.find()
      .sort({ timestamp: -1 })
      .limit(50);
    res.json({ success: true, predictions });
  } catch (error) {
    res.status(500).json({ success: false, error: error.message });
  }
});

// Serve frontend
app.get("*", (req, res) => {
  res.sendFile(path.join(__dirname, "..", "frontend", "public", "index.html"));
});

// Start server
app.listen(PORT, () => {
  console.log(`?? Server is running on http://localhost:${PORT}`);
  console.log(`?? Upload directory: ${path.join(__dirname, "uploads")}`);
  console.log(`???  MongoDB connected`);
  console.log(`?? Frontend: http://localhost:${PORT}`);
  console.log(`?? API: http://localhost:${PORT}/api/predict-v2`);
});
