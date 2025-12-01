import sys
import os
import torch
import numpy as np
import cv2
from PIL import Image
import io
import base64
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Add PanDerm/segmentation to path
# Try to locate PanDerm relative to current working directory
PANDERM_PATH = os.path.abspath(os.path.join(os.getcwd(), '..', 'PanDerm', 'segmentation'))

if PANDERM_PATH not in sys.path:
    sys.path.append(PANDERM_PATH)

# Global model variable
model = None
is_mock_mode = False

def load_model_logic():
    global model, is_mock_mode

    # Check dependencies and import
    try:
        from models.cae_seg import CAEv2_seg
        import models.cae_backbone # Register CAE backbone
    except ImportError as e:
        print(f"Warning: Missing dependencies or PanDerm code: {e}")
        print("Switching to MOCK mode.")
        is_mock_mode = True
        return

    # Base (ViT-B/16) configuration
    config_filename = 'cae_config_base.py'
    weight_filename = 'panderm_bb_data6_checkpoint-499.pth'

    config_path = os.path.join(PANDERM_PATH, 'models', config_filename)
    weight_path = os.path.join(PANDERM_PATH, 'model_weights', weight_filename)

    if not os.path.exists(weight_path):
        print(f"Warning: Weight file not found at `{weight_path}`.")
        print("Switching to MOCK mode.")
        is_mock_mode = True
        return

    try:
        loaded_model = CAEv2_seg(config_path=config_path, weight_path=weight_path)
        loaded_model.eval()
        if torch.cuda.is_available():
            loaded_model = loaded_model.cuda()
        model = loaded_model
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error initializing model: {e}")
        print("Switching to MOCK mode.")
        is_mock_mode = True

# Initialize model on startup
load_model_logic()

def encode_image(image):
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')

@app.route('/api/status', methods=['GET'])
def status():
    return jsonify({
        "status": "running",
        "mock_mode": is_mock_mode,
        "model_loaded": model is not None
    })

@app.route('/api/segment', methods=['POST'])
def segment():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    try:
        image = Image.open(file.stream).convert('RGB')
        img_np = np.array(image)
        original_size = image.size # (W, H)

        if is_mock_mode or model is None:
            # Mock inference: Create a circle mask in the center
            mask_resized = np.zeros((original_size[1], original_size[0]), dtype=np.uint8)
            # Draw a circle
            center = (original_size[0]//2, original_size[1]//2)
            radius = min(original_size)//4
            cv2.circle(mask_resized, center, radius, 1, -1)

        else:
            # Real Inference
            # Resize to 224x224
            img_resized = cv2.resize(img_np, (224, 224))

            # Normalize
            mean = np.array([0.5, 0.5, 0.5])
            std = np.array([0.5, 0.5, 0.5])
            img_norm = (img_resized / 255.0 - mean) / std
            img_tensor = torch.from_numpy(img_norm).permute(2, 0, 1).float().unsqueeze(0)

            if torch.cuda.is_available():
                img_tensor = img_tensor.cuda()

            with torch.no_grad():
                output = model(img_tensor)
                # Output shape: [1, 2, 224, 224]
                pred_mask = torch.argmax(output, dim=1).squeeze().cpu().numpy()

            # Resize mask back to original size
            mask_resized = cv2.resize(pred_mask.astype(np.uint8), original_size, interpolation=cv2.INTER_NEAREST)

        # Generate result images
        # 1. Mask Image (Black/White) -> Scale to 0-255
        mask_image_np = (mask_resized * 255).astype(np.uint8)
        mask_image = Image.fromarray(mask_image_np)

        # 2. Overlay Image
        # Create colored mask (Red)
        colored_mask = np.zeros_like(img_np)
        colored_mask[mask_resized == 1] = [255, 0, 0] # Red

        overlay_np = cv2.addWeighted(img_np, 0.7, colored_mask, 0.3, 0)
        overlay_image = Image.fromarray(overlay_np)

        return jsonify({
            "original": encode_image(image),
            "mask": encode_image(mask_image),
            "overlay": encode_image(overlay_image),
            "mock": is_mock_mode
        })

    except Exception as e:
        print(f"Error during segmentation: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
