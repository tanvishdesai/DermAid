# Implementation Guide: DermAid

## Project Title
**DermAid - AI Skin Lesion Detector for Underserved Communities**

## Problem & Solution
*   **Problem:** Rural areas in India lack dermatologists, leading to late detection of skin diseases like melanoma or eczema.
*   **Solution:** A mobile-web app that uses a lightweight CNN to detect skin lesions from photos, provides risk scores, and offers explanations in regional languages (Gujarati).

## Architecture
```mermaid
graph TD
    A[Patient/User] -->|Take Photo| B[Mobile Web App (PWA)]
    B -->|Resize & Normalize| C[Preprocessing (Client-side JS or Backend)]
    C -->|Inference Request| D[AI Model (TensorFlow Lite)]
    D -->|Prediction (Class + Confidence)| E[Results Engine]
    E -->|Translate Output| F[Localization API]
    F -->|Gujarati Report| B
    B -->|High Risk?| G[Telehealth Connect Simulation]
```

## Tech Stack
*   **Frontend:** HTML5/JavaScript (Vanilla or React) or Gradio (for fast demo).
*   **Backend:** Python (Flask) - optional if using TensorFlow.js for client-side inference.
*   **ML/AI:** TensorFlow / Keras, TensorFlow Lite (for mobile optimization).
*   **Translation:** Google Translate API.

## Modules
1.  **Camera Module:** Accesses device camera to capture high-res macro shots.
2.  **Preprocessing Module:** Resizes image to model input size (e.g., 224x224), normalizes pixel values.
3.  **Diagnosis Engine:** The CNN model classifying the image into categories (e.g., Benign, Malignant, Eczema, Infection).
4.  **Explanation Module:** Maps the predicted class to a user-friendly description and translates it.
5.  **Report Card:** Generates a PDF or screen showing the image, diagnosis, and "Next Steps" (e.g., "Consult a doctor immediately").

## ML Model & Training
*   **Model Architecture:** **MobileNetV2** or **EfficientNet-B0**. These are designed for mobile devices (low latency, small size) which is crucial for rural deployment.
*   **Training Strategy:** Transfer Learning. Load pre-trained MobileNetV2 (trained on ImageNet) and fine-tune the last few layers on skin lesion data.
*   **Dataset:**
    *   **HAM10000 ("Human Against Machine with 10000 training images"):** The gold standard dataset for dermatoscopic images.
    *   **ISIC Archive:** International Skin Imaging Collaboration.
*   **Classes:** `Melanoma` (Cancer), `Nevus` (Mole), `Benign Keratosis`, `Dermatofibroma`.

## Implementation Steps
1.  **Data Setup:** Download HAM10000 dataset from Kaggle.
2.  **Training (Colab):**
    *   Load MobileNetV2 with `include_top=False`.
    *   Add a GlobalAveragePooling layer and a Dense output layer (softmax).
    *   Train for 20 epochs.
    *   Save model as `.h5` and convert to TFLite (`.tflite`) if deploying on edge.
3.  **Web App:**
    *   Use **Gradio** for the fastest implementation.
    *   `interface = gr.Interface(fn=predict_skin, inputs=gr.Image(), outputs="text")`.
4.  **Localization:**
    *   Inside the `predict_skin` function, take the English result and pass it to `googletrans` to get the Gujarati string.
    *   Return both English and Gujarati text.
