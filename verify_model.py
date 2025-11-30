import tensorflow as tf
import os

MODEL_PATH = "dermaid_enhanced.h5"

print(f"Checking {MODEL_PATH}...")

if os.path.exists(MODEL_PATH):
    file_size = os.path.getsize(MODEL_PATH) / (1024 * 1024)
    print(f"File found. Size: {file_size:.2f} MB")
    
    try:
        print(f"Attempting to load model...")
        model = tf.keras.models.load_model(MODEL_PATH)
        print("\nSUCCESS: Model loaded successfully!")
        print("The file is likely valid and corresponds to the last successful checkpoint.")
        print("You can use this file for inference or further training.")
    except Exception as e:
        print(f"\nERROR: Failed to load model. The file might be corrupted due to the crash.")
        print(f"Error details: {e}")
        print("\nRECOMMENDATION: You should rerun the training script with the new fix.")
else:
    print(f"File {MODEL_PATH} not found in the current directory.")
