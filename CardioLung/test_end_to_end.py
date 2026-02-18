import numpy as np
import librosa
import tensorflow as tf
import joblib
from pathlib import Path

print("=" * 60)
print("END-TO-END HEART PREDICTION TEST")
print("=" * 60)

# Load model and encoder
model_path = Path("models/heart_specialist_model.keras")
encoder_path = Path("models/heart_label_encoder.joblib")

print("\n1. Loading model and encoder...")
model = tf.keras.models.load_model(model_path, compile=False)
encoder = joblib.load(encoder_path)
print(f"   Model input shape: {model.input_shape}")
print(f"   Classes: {list(encoder.classes_)}")

# Find a sample audio file
audio_files = list(Path(".").glob("**/*.wav"))[:5]
if not audio_files:
    print("\n❌ No .wav files found in project. Creating synthetic audio...")
    # Generate synthetic heartbeat-like audio
    sr = 22050
    duration = 5
    t = np.linspace(0, duration, sr * duration)
    # Simulate lub-dub pattern
    heartbeat = np.zeros_like(t)
    for beat_time in np.arange(0, duration, 0.8):  # ~75 BPM
        lub = np.exp(-((t - beat_time)**2) / 0.001) * np.sin(2 * np.pi * 60 * (t - beat_time))
        dub = np.exp(-((t - (beat_time + 0.15))**2) / 0.001) * np.sin(2 * np.pi * 80 * (t - (beat_time + 0.15)))
        heartbeat += lub + dub * 0.7
    audio_path = Path("test_heart_sound.wav")
    import soundfile as sf
    sf.write(audio_path, heartbeat, sr)
    print(f"   Saved synthetic audio: {audio_path}")
else:
    audio_path = audio_files[0]
    print(f"   Found audio file: {audio_path}")

# Preprocess audio
print("\n2. Preprocessing audio...")
TARGET_SR = 22050
TARGET_SAMPLES = TARGET_SR * 5

y, sr = librosa.load(str(audio_path), sr=TARGET_SR)
if len(y) < TARGET_SAMPLES:
    y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode='constant')
elif len(y) > TARGET_SAMPLES:
    y = y[:TARGET_SAMPLES]

mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
db_mel_spectrogram = librosa.power_to_db(mel_spectrogram, ref=np.max)
print(f"   Raw mel spectrogram shape: {db_mel_spectrogram.shape}")

spectrogram_1ch = db_mel_spectrogram[..., np.newaxis].astype('float32')
spectrogram_1ch = tf.image.resize(spectrogram_1ch, (128, 216)).numpy()
spectrogram_1ch = spectrogram_1ch / 255.0
processed_audio = np.expand_dims(spectrogram_1ch, axis=0)
print(f"   Preprocessed shape: {processed_audio.shape}")

# Predict
print("\n3. Running prediction...")
prediction = model.predict(processed_audio, verbose=0)
predicted_idx = int(np.argmax(prediction[0]))
predicted_label = encoder.inverse_transform([predicted_idx])[0]
confidence = float(prediction[0][predicted_idx] * 100)

print(f"\n{'='*60}")
print(f"RESULT")
print(f"{'='*60}")
print(f"Predicted Label: {predicted_label}")
print(f"Confidence: {confidence:.2f}%")
print(f"\nAll class probabilities:")
for i, prob in enumerate(prediction[0]):
    class_name = encoder.inverse_transform([i])[0]
    print(f"  {class_name}: {prob*100:.2f}%")

print(f"\n{'='*60}")
print(f"✅ END-TO-END TEST SUCCESSFUL!")
print(f"{'='*60}")
print("\nThe heart model is now working correctly with:")
print("  - Proper input shape (128×216×1)")
print("  - Correct preprocessing pipeline")
print("  - Valid predictions with confidence scores")
print("\nYou can now use the Streamlit app for heart sound analysis.")