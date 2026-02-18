import tensorflow as tf
import numpy as np
import librosa
from pathlib import Path

print("=" * 60)
print("HEART MODEL ARCHITECTURE & TEST INFERENCE")
print("=" * 60)

# Load the working model
model_path = Path("models/heart_specialist_model.keras")
print(f"\nLoading: {model_path.name}")
model = tf.keras.models.load_model(model_path, compile=False)

print(f"\n✅ Model loaded successfully!")
print(f"Input Shape: {model.input_shape}")  # (None, 128, 216, 1)
print(f"Output Shape: {model.output_shape}") # (None, 5)

print("\n" + "="*60)
print("FULL MODEL ARCHITECTURE")
print("="*60)
model.summary(line_length=100)

print("\n" + "="*60)
print("KEY OBSERVATIONS")
print("="*60)
print(f"- Expected input: (batch, 128, 216, 1)")
print(f"- Height: 128 mel bins")
print(f"- Width: 216 time frames")
print(f"- Channels: 1 (single-channel grayscale)")
print(f"- Flattened size before Dense: 55,296 (16×27×128)")
print(f"- Output classes: 5")

print("\n" + "="*60)
print("INFERENCE TEST")
print("="*60)

# Create dummy input matching expected shape
dummy_input = np.random.randn(1, 128, 216, 1).astype('float32')
print(f"\nTest input shape: {dummy_input.shape}")

try:
    prediction = model.predict(dummy_input, verbose=0)
    print(f"✅ Prediction successful!")
    print(f"Output shape: {prediction.shape}")
    print(f"Output probabilities (sum={prediction.sum():.4f}):")
    for i, prob in enumerate(prediction[0]):
        print(f"  Class {i}: {prob:.4f}")
except Exception as e:
    print(f"❌ Prediction failed: {e}")

print("\n" + "="*60)
print("WHAT THIS MEANS FOR PREPROCESSING")
print("="*60)
print("""
To use this model, audio preprocessing must produce:
  - 128 mel frequency bins
  - 216 time frames (approx 4.9 seconds at SR=22050, hop_length=512)
  - Single channel (grayscale mel spectrogram)
  
Current pipeline in cardio_lung/pipeline.py:
  - Uses 128 mel bins ✅
  - Resizes to 224×224 ❌ (should be 128×216)
  - Uses 1 channel ✅
  
FIX NEEDED:
  Replace tf.image.resize(spectrogram_1ch, (IMG_SIZE, IMG_SIZE))
  With:    tf.image.resize(spectrogram_1ch, (128, 216))
""")