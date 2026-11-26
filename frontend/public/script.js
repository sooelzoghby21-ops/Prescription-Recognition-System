/**
 * Frontend JavaScript for Prescription Recognition System
 */

const uploadArea = document.getElementById("uploadArea");
const fileInput = document.getElementById("fileInput");
const previewSection = document.getElementById("previewSection");
const previewImage = document.getElementById("previewImage");
const predictBtn = document.getElementById("predictBtn");
const clearBtn = document.getElementById("clearBtn");
const resultSection = document.getElementById("resultSection");
const loading = document.getElementById("loading");
const error = document.getElementById("error");
const errorMessage = document.getElementById("errorMessage");

// Upload area click
uploadArea.addEventListener("click", () => {
  fileInput.click();
});

// File input change
fileInput.addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (file) {
    handleFile(file);
  }
});

// Drag and drop
uploadArea.addEventListener("dragover", (e) => {
  e.preventDefault();
  uploadArea.classList.add("dragover");
});

uploadArea.addEventListener("dragleave", () => {
  uploadArea.classList.remove("dragover");
});

uploadArea.addEventListener("drop", (e) => {
  e.preventDefault();
  uploadArea.classList.remove("dragover");

  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith("image/")) {
    handleFile(file);
  } else {
    showError("Please drop an image file");
  }
});

// Handle file
function handleFile(file) {
  // Validate file type
  if (!file.type.startsWith("image/")) {
    showError("Please select an image file");
    return;
  }

  // Validate file size (10MB)
  if (file.size > 10 * 1024 * 1024) {
    showError("File size must be less than 10MB");
    return;
  }

  // Hide error
  hideError();

  // Show preview
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImage.src = e.target.result;
    previewSection.style.display = "block";
    resultSection.style.display = "none";
  };
  reader.readAsDataURL(file);
}

// Predict button
predictBtn.addEventListener("click", async () => {
  const file = fileInput.files[0];
  if (!file) {
    showError("Please select an image first");
    return;
  }

  await predictImage(file);
});

// Clear button
clearBtn.addEventListener("click", () => {
  fileInput.value = "";
  previewSection.style.display = "none";
  resultSection.style.display = "none";
  hideError();
});

// Predict image
async function predictImage(file) {
  // Show loading
  loading.style.display = "block";
  resultSection.style.display = "none";
  hideError();
  predictBtn.disabled = true;

  try {
    const formData = new FormData();
    formData.append("image", file);

    const response = await fetch("/api/predict-v2", {
      method: "POST",
      body: formData,
    });

    // Check if response is ok before parsing JSON
    if (!response.ok) {
      const errorData = await response
        .json()
        .catch(() => ({ error: "Server error occurred" }));
      throw new Error(errorData.error || `Server error: ${response.status}`);
    }

    const data = await response.json();

    if (data.success) {
      displayResults(data);
    } else {
      throw new Error(data.error || "Prediction failed");
    }
  } catch (err) {
    console.error("Prediction error:", err);
    showError(err.message || "Failed to predict. Please try again.");
  } finally {
    loading.style.display = "none";
    predictBtn.disabled = false;
  }
}

// Display results
function displayResults(data) {
  const predictedLabel = document.getElementById("predictedLabel");
  const confidence = document.getElementById("confidence");
  const topPredictions = document.getElementById("topPredictions");

  predictedLabel.textContent = data.prediction || "Unknown";
  confidence.textContent = (data.confidence * 100).toFixed(2);

  // Display top 3 predictions
  topPredictions.innerHTML = "";
  if (data.top_3 && data.top_3.length > 0) {
    data.top_3.forEach((pred, index) => {
      const li = document.createElement("li");
      li.innerHTML = `
                <span class="label">${index + 1}. ${pred.label}</span>
                <span class="conf">${(pred.confidence * 100).toFixed(2)}%</span>
            `;
      topPredictions.appendChild(li);
    });
  }

  resultSection.style.display = "block";
  resultSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// Show error
function showError(message) {
  errorMessage.textContent = message;
  error.style.display = "block";
}

// Hide error
function hideError() {
  error.style.display = "none";
}
