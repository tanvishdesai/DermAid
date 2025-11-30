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

## ML Model & Inference
*   **Model Architecture:** **PanDerm (ViT-L/16)**. A state-of-the-art medical image segmentation model based on Vision Transformers.
*   **Inference Strategy:** Use pre-trained PanDerm weights. No fine-tuning required.
*   **Classes:** Binary segmentation (Lesion vs Background).

## Implementation Steps
1.  **Setup:**
    *   Ensure the **PanDerm** repository is cloned into the `DermAid` folder.
    *   Install dependencies: `pip install -r PanDerm/segmentation/requirements.txt` and `pip install mmengine mmsegmentation`.
2.  **Model Weights:**
    *   Download the **PanDerm ViT-L/16** model weights (e.g., `panderm_ll_data6_checkpoint-499.pth`).
    *   Place the weights file in: `DermAid/PanDerm/segmentation/model_weights/`.
3.  **Web App (Streamlit):**
    *   Run the Streamlit app: `streamlit run app.py`.
    *   Upload a skin lesion image.
    *   The app will display the segmentation mask and overlay.

