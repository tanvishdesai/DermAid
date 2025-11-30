import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB4, DenseNet121, ResNet50V2
from tensorflow.keras.layers import (Dense, GlobalAveragePooling2D, Dropout, 
                                     Concatenate, BatchNormalization, Input,
                                     Multiply, Lambda, Add, Activation)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (ReduceLROnPlateau, EarlyStopping, 
                                        ModelCheckpoint, LearningRateScheduler)
from tensorflow.keras.regularizers import l2
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
import seaborn as sns

# ==========================================
# Configuration
# ==========================================
DATASET_PATH = "/kaggle/input/skin-cancer-mnist-ham10000"
METADATA_FILE = os.path.join(DATASET_PATH, "HAM10000_metadata.csv")
IMG_HEIGHT = 256
IMG_WIDTH = 256
BATCH_SIZE = 16
EPOCHS = 50
INITIAL_LEARNING_RATE = 0.001
NUM_CLASSES = 7
MODEL_SAVE_PATH = "dermaid_enhanced.keras"

# ==========================================
# 1. Advanced Data Loading with Class Balancing
# ==========================================

def load_data():
    if not os.path.exists(METADATA_FILE):
        print(f"Error: Metadata file {METADATA_FILE} not found.")
        return None, None, None, None

    df = pd.read_csv(METADATA_FILE)
    
    # Map image_id to full path
    image_path_map = {}
    for part in ["HAM10000_images_part_1", "HAM10000_images_part_2"]:
        part_dir = os.path.join(DATASET_PATH, part)
        if os.path.exists(part_dir):
            print(f"Scanning {part_dir}...")
            for fname in os.listdir(part_dir):
                if fname.endswith(".jpg"):
                    img_id = os.path.splitext(fname)[0]
                    image_path_map[img_id] = os.path.join(part_dir, fname)
        else:
            print(f"Warning: Directory {part_dir} not found.")
            
    df['path'] = df['image_id'].map(image_path_map)
    df['exists'] = df['path'].notna() & df['path'].map(lambda x: os.path.exists(x) if isinstance(x, str) else False)
    print(f"Found {df['exists'].sum()} images out of {len(df)}")
    df = df[df['exists']]
    
    target_col = 'dx'
    
    # Print class distribution
    print("\nClass Distribution:")
    print(df[target_col].value_counts())
    
    # Compute class weights for imbalanced dataset
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(df[target_col]),
        y=df[target_col]
    )
    class_weight_dict = dict(enumerate(class_weights))
    print("\nClass Weights:", class_weight_dict)
    
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df[target_col])
    
    return train_df, val_df, target_col, class_weight_dict

# ==========================================
# 2. Advanced Data Augmentation
# ==========================================

def get_generators(train_df, val_df, target_col):
    # More aggressive augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=40,
        width_shift_range=0.3,
        height_shift_range=0.3,
        shear_range=0.3,
        zoom_range=0.3,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='reflect'
    )
    
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    train_generator = train_datagen.flow_from_dataframe(
        train_df,
        x_col='path',
        y_col=target_col,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )
    
    val_generator = val_datagen.flow_from_dataframe(
        val_df,
        x_col='path',
        y_col=target_col,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    return train_generator, val_generator

# ==========================================
# 3. Squeeze-and-Excitation Attention Block
# ==========================================

def se_block(input_tensor, reduction_ratio=16):
    """Squeeze-and-Excitation block for channel attention"""
    channels = input_tensor.shape[-1]
    
    # Squeeze
    se = GlobalAveragePooling2D()(input_tensor)
    
    # Excitation
    se = Dense(channels // reduction_ratio, activation='relu', kernel_regularizer=l2(0.0001))(se)
    se = Dense(channels, activation='sigmoid')(se)
    
    # Scale
    se = tf.keras.layers.Reshape((1, 1, channels))(se)
    return Multiply()([input_tensor, se])

# ==========================================
# 4. Multi-Scale Feature Fusion Ensemble
# ==========================================

def build_advanced_model(num_classes):
    """
    Advanced ensemble architecture combining:
    1. EfficientNetB4 (state-of-the-art efficiency)
    2. DenseNet121 (feature reuse)
    3. ResNet50V2 (deep residual learning)
    With SE attention blocks and multi-scale fusion
    """
    
    input_layer = Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    
    # ===== Branch 1: EfficientNetB4 =====
    efficient_base = EfficientNetB4(weights='imagenet', include_top=False)
    efficient_base.trainable = False
    efficient_base._name = 'efficientnetb4'
    
    x1 = efficient_base(input_layer)
    x1 = se_block(x1, reduction_ratio=16)
    x1 = GlobalAveragePooling2D(name='gap_efficient')(x1)
    x1 = BatchNormalization(name='bn_efficient')(x1)
    x1 = Dropout(0.5, name='dropout_efficient')(x1)
    
    # ===== Branch 2: DenseNet121 =====
    densenet_base = DenseNet121(weights='imagenet', include_top=False)
    densenet_base.trainable = False
    densenet_base._name = 'densenet121'
    
    x2 = densenet_base(input_layer)
    x2 = se_block(x2, reduction_ratio=16)
    x2 = GlobalAveragePooling2D(name='gap_densenet')(x2)
    x2 = BatchNormalization(name='bn_densenet')(x2)
    x2 = Dropout(0.5, name='dropout_densenet')(x2)
    
    # ===== Branch 3: ResNet50V2 =====
    resnet_base = ResNet50V2(weights='imagenet', include_top=False)
    resnet_base.trainable = False
    resnet_base._name = 'resnet50v2'
    
    x3 = resnet_base(input_layer)
    x3 = se_block(x3, reduction_ratio=16)
    x3 = GlobalAveragePooling2D(name='gap_resnet')(x3)
    x3 = BatchNormalization(name='bn_resnet')(x3)
    x3 = Dropout(0.5, name='dropout_resnet')(x3)
    
    # ===== Feature Fusion with Attention =====
    concat = Concatenate(name='feature_fusion')([x1, x2, x3])
    
    # Dense layers with residual connection
    dense1 = Dense(1024, kernel_regularizer=l2(0.0001))(concat)
    dense1 = BatchNormalization()(dense1)
    dense1 = Activation('relu')(dense1)
    dense1 = Dropout(0.6)(dense1)
    
    dense2 = Dense(512, kernel_regularizer=l2(0.0001))(dense1)
    dense2 = BatchNormalization()(dense2)
    dense2 = Activation('relu')(dense2)
    dense2 = Dropout(0.5)(dense2)
    
    # Output layer
    predictions = Dense(num_classes, activation='softmax', name='output')(dense2)
    
    model = Model(inputs=input_layer, outputs=predictions, name='DermAID_Advanced')
    
    return model

# ==========================================
# 5. Custom Learning Rate Schedule
# ==========================================

def cosine_decay_with_warmup(epoch, initial_lr=INITIAL_LEARNING_RATE, warmup_epochs=5, total_epochs=EPOCHS):
    """Cosine decay with warmup for better convergence"""
    if epoch < warmup_epochs:
        return initial_lr * (epoch + 1) / warmup_epochs
    else:
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        return initial_lr * 0.5 * (1 + np.cos(np.pi * progress))

# ==========================================
# 6. Advanced Training Pipeline
# ==========================================

def train_model():
    train_df, val_df, target_col, class_weight_dict = load_data()
    
    if train_df is None:
        return

    train_gen, val_gen = get_generators(train_df, val_df, target_col)
    
    model = build_advanced_model(len(train_gen.class_indices))
    
    # Print model summary
    print("\n" + "="*50)
    print("MODEL ARCHITECTURE")
    print("="*50)
    model.summary()
    print(f"\nTotal Parameters: {model.count_params():,}")
    
    # Compile with label smoothing for better generalization
    model.compile(
        optimizer=Adam(learning_rate=INITIAL_LEARNING_RATE),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    
    # Advanced callbacks
    callbacks = [
        # Learning rate scheduler with warmup
        LearningRateScheduler(cosine_decay_with_warmup, verbose=1),
        
        # Reduce LR on plateau as backup
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        
        # Early stopping
        EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Model checkpoint
        ModelCheckpoint(
            MODEL_SAVE_PATH,
            monitor='val_auc',
            mode='max',
            save_best_only=True,
            verbose=1
        )
    ]
    
    print("\n" + "="*50)
    print("PHASE 1: Training with Frozen Base Models")
    print("="*50)
    
    history_phase1 = model.fit(
        train_gen,
        epochs=20,
        validation_data=val_gen,
        steps_per_epoch=len(train_df) // BATCH_SIZE,
        validation_steps=len(val_df) // BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=callbacks
    )
    
    # ===== Fine-tuning Phase =====
    print("\n" + "="*50)
    print("PHASE 2: Fine-tuning with Unfrozen Layers")
    print("="*50)
    
    # Unfreeze the base models for fine-tuning
    efficient_base = None
    densenet_base = None
    resnet_base = None
    
    for layer in model.layers:
        if layer.name == 'efficientnetb4':
            efficient_base = layer
        elif layer.name == 'densenet121':
            densenet_base = layer
        elif layer.name == 'resnet50v2':
            resnet_base = layer
    
    # Unfreeze the base models
    if efficient_base:
        efficient_base.trainable = True
    if densenet_base:
        densenet_base.trainable = True
    if resnet_base:
        resnet_base.trainable = True
    
    # Recompile with lower learning rate
    model.compile(
        optimizer=Adam(learning_rate=INITIAL_LEARNING_RATE * 0.1),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    
    history_phase2 = model.fit(
        train_gen,
        epochs=30,
        validation_data=val_gen,
        steps_per_epoch=len(train_df) // BATCH_SIZE,
        validation_steps=len(val_df) // BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        initial_epoch=20
    )
    
    # Combine histories
    history = {
        'accuracy': history_phase1.history['accuracy'] + history_phase2.history['accuracy'],
        'val_accuracy': history_phase1.history['val_accuracy'] + history_phase2.history['val_accuracy'],
        'loss': history_phase1.history['loss'] + history_phase2.history['loss'],
        'val_loss': history_phase1.history['val_loss'] + history_phase2.history['val_loss'],
        'auc': history_phase1.history['auc'] + history_phase2.history['auc'],
        'val_auc': history_phase1.history['val_auc'] + history_phase2.history['val_auc']
    }
    
    print(f"\nModel saved to {MODEL_SAVE_PATH}")
    
    # ==========================================
    # 7. Comprehensive Evaluation
    # ==========================================
    
    print("\n" + "="*50)
    print("FINAL EVALUATION")
    print("="*50)
    
    val_loss, val_acc, val_auc = model.evaluate(val_gen)
    print(f"\nValidation Accuracy: {val_acc:.4f}")
    print(f"Validation AUC: {val_auc:.4f}")
    
    # Predictions
    Y_pred = model.predict(val_gen)
    y_pred = np.argmax(Y_pred, axis=1)
    y_true = val_gen.classes
    
    # Classification Report
    class_names = list(train_gen.class_indices.keys())
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # ==========================================
    # 8. Advanced Visualizations
    # ==========================================
    
    fig = plt.figure(figsize=(20, 12))
    
    # Training curves
    epochs_range = range(len(history['accuracy']))
    
    plt.subplot(2, 3, 1)
    plt.plot(epochs_range, history['accuracy'], label='Training Accuracy', linewidth=2)
    plt.plot(epochs_range, history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    plt.axvline(x=20, color='r', linestyle='--', label='Fine-tuning Start')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 3, 2)
    plt.plot(epochs_range, history['loss'], label='Training Loss', linewidth=2)
    plt.plot(epochs_range, history['val_loss'], label='Validation Loss', linewidth=2)
    plt.axvline(x=20, color='r', linestyle='--', label='Fine-tuning Start')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 3, 3)
    plt.plot(epochs_range, history['auc'], label='Training AUC', linewidth=2)
    plt.plot(epochs_range, history['val_auc'], label='Validation AUC', linewidth=2)
    plt.axvline(x=20, color='r', linestyle='--', label='Fine-tuning Start')
    plt.legend(loc='lower right')
    plt.title('Training and Validation AUC', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('AUC')
    plt.grid(True, alpha=0.3)
    
    # Confusion Matrix
    plt.subplot(2, 3, 4)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Normalized Confusion Matrix
    plt.subplot(2, 3, 5)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='RdYlGn',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Normalized Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Per-class accuracy
    plt.subplot(2, 3, 6)
    class_accuracy = cm_normalized.diagonal()
    plt.barh(class_names, class_accuracy, color='steelblue')
    plt.xlabel('Accuracy')
    plt.title('Per-Class Accuracy', fontsize=14, fontweight='bold')
    plt.xlim(0, 1)
    for i, v in enumerate(class_accuracy):
        plt.text(v + 0.01, i, f'{v:.3f}', va='center')
    
    plt.tight_layout()
    plt.savefig('advanced_training_results.png', dpi=300, bbox_inches='tight')
    print("\nAdvanced training results saved to advanced_training_results.png")
    
    # Print final statistics
    print("\n" + "="*50)
    print("FINAL STATISTICS")
    print("="*50)
    print(f"Best Validation Accuracy: {max(history['val_accuracy']):.4f}")
    print(f"Best Validation AUC: {max(history['val_auc']):.4f}")
    print(f"Final Validation Accuracy: {val_acc:.4f}")
    print(f"Final Validation AUC: {val_auc:.4f}")

if __name__ == "__main__":
    print("="*50)
    print("DERMAID ADVANCED - Enhanced Skin Cancer Classification")
    print("="*50)
    train_model()