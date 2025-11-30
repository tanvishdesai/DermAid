import streamlit as st
import sys
import os
import torch
import numpy as np
import cv2
from PIL import Image
import tempfile

# Add PanDerm/segmentation to path
PANDERM_PATH = os.path.join(os.getcwd(), 'PanDerm', 'segmentation')
if PANDERM_PATH not in sys.path:
    sys.path.append(PANDERM_PATH)

st.set_page_config(page_title="DermAid", page_icon="🩺")

st.title("🩺 DermAid: Skin Lesion Segmentation")
st.markdown("Using **PanDerm** model for high-precision skin lesion segmentation.")

# Model Selection
model_type = st.sidebar.selectbox(
    "Select Model Size",
    ("Large (ViT-L/16)", "Base (ViT-B/16)"),
    index=0
)

# Check dependencies
try:
    from models.cae_seg import CAEv2_seg
    import models.cae_backbone # Register CAE backbone
    from mmengine.config import Config
    from mmseg.models.utils import resize
except ImportError as e:
    st.error(f"Missing dependencies: {e}")
    st.info("Please install requirements: `pip install -r PanDerm/segmentation/requirements.txt` and `pip install mmengine mmsegmentation`")
    st.stop()

# Load Model
@st.cache_resource
def load_model(model_selection):
    # Define paths
    if "Large" in model_selection:
        config_filename = 'cae_config.py'
        weight_filename = 'panderm_ll_data6_checkpoint-499.pth'
    else:
        config_filename = 'cae_config_base.py'
        weight_filename = 'panderm_bb_data6_checkpoint-499.pth'

    config_path = os.path.join(PANDERM_PATH, 'models', config_filename)
    weight_path = os.path.join(PANDERM_PATH, 'model_weights', weight_filename)
    
    if not os.path.exists(weight_path):
        st.warning(f"⚠️ Weight file not found at `{weight_path}`.")
        st.info(f"Please download the {model_selection} weights and place them in the above location.")
        return None
    
    try:
        model = CAEv2_seg(config_path=config_path, weight_path=weight_path)
        model.eval()
        if torch.cuda.is_available():
            model = model.cuda()
        return model
    except Exception as e:
        st.error(f"Error initializing model: {e}")
        return None

with st.spinner(f"Loading PanDerm {model_type} Model..."):
    model = load_model(model_type)

if model is None:
    st.stop()

st.success("Model loaded successfully!")

uploaded_file = st.file_uploader("Upload a skin lesion image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    col1, col2 = st.columns(2)
    
    image = Image.open(uploaded_file).convert('RGB')
    with col1:
        st.image(image, caption='Uploaded Image', use_column_width=True)
    
    # Preprocess
    img_np = np.array(image)
    # Resize to 224x224 (as per PanDerm config)
    img_resized = cv2.resize(img_np, (224, 224))
    
    # Normalize (mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5] as per dataset_seg.py)
    mean = np.array([0.5, 0.5, 0.5])
    std = np.array([0.5, 0.5, 0.5])
    
    img_norm = (img_resized / 255.0 - mean) / std
    img_tensor = torch.from_numpy(img_norm).permute(2, 0, 1).float().unsqueeze(0)
    
    if torch.cuda.is_available():
        img_tensor = img_tensor.cuda()
        
    if st.button("Run Segmentation", type="primary"):
        with st.spinner('Segmenting lesion...'):
            try:
                with torch.no_grad():
                    output = model(img_tensor)
                
                # Output shape: [1, 2, 224, 224] (num_classes=2)
                # Argmax to get mask
                pred_mask = torch.argmax(output, dim=1).squeeze().cpu().numpy()
                
                # Resize mask back to original image size
                original_size = image.size # (W, H)
                mask_resized = cv2.resize(pred_mask.astype(np.uint8), original_size, interpolation=cv2.INTER_NEAREST)
                
                # Display results
                with col2:
                    st.image(mask_resized * 255, caption='Segmentation Mask', clamp=True, use_column_width=True)
                
                # Overlay
                st.subheader("Lesion Overlay")
                
                # Create colored mask (Red)
                colored_mask = np.zeros_like(img_np)
                colored_mask[mask_resized == 1] = [255, 0, 0] 
                
                # Blend
                overlay = cv2.addWeighted(img_np, 0.7, colored_mask, 0.3, 0)
                st.image(overlay, caption='Overlay Result', use_column_width=True)
                
            except Exception as e:
                st.error(f"Inference failed: {e}")
