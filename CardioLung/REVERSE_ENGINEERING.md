# Heart Sound Classification - Reverse Engineered from Training

## Overview
Created standalone classifier that exactly replicates the preprocessing pipeline from `Cardio.ipynb` training notebook.

## Training Pipeline (from Cardio.ipynb)

```python
# 1. Load spectrograms (pre-saved as .npy files)
spectrograms = []
labels = []
for filename in os.listdir(PROCESSED_HEART_PATH):
    spectrogram = np.load(file_path)
    spectrograms.append(spectrogram)

# 2. Convert to 3-channel RGB
X = np.array(spectrograms)
X = np.repeat(X, 3, axis=-1)  # KEY: Repeat to 3 channels

# 3. Normalize
X_train = X_train.astype('float32') / 255.0  # KEY: Divide by 255

# 4. Model architecture
model = Sequential([
    Input(shape=(X_train.shape[1], X_train.shape[2], 3)),
    Resizing(224, 224),  # KEY: Model resizes internally
    data_augmentation,
    EfficientNetV2B0(...),
    GlobalAveragePooling2D(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])
```

## Inference Pipeline (reverse engineered)

```python
# 1. Load raw audio
y, sr = librosa.load(audio_path, sr=22050)

# 2. Pad/trim to 5 seconds
target_samples = 22050 * 5
y = pad_or_trim(y, target_samples)

# 3. Generate mel spectrogram
mel_spec = librosa.feature.melspectrogram(
    y=y, sr=22050, n_mels=128, n_fft=2048, hop_length=512
)
mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

# 4. Convert to 3-channel RGB (match training)
mel_spec_3ch = np.repeat(mel_spec_db[..., np.newaxis], 3, axis=-1)

# 5. Normalize (match training)
mel_spec_norm = mel_spec_3ch.astype('float32') / 255.0

# 6. Predict (model resizes to 224x224 internally)
prediction = model.predict(mel_spec_norm)
```

## Files Created

### 1. `heart_classifier.py`
**Class-based implementation** - Reusable heart sound classifier
- `HeartSoundClassifier` class with:
  - `preprocess_audio()` - Matches training preprocessing exactly
  - `predict()` - Single file prediction with visualization
  - `predict_batch()` - Batch processing
  - `get_class_descriptions()` - Medical info for each class

### 2. `heart_sound_analyzer.py`
**Command-line tool** - Interactive analyzer
- Analyze single files
- Batch process directories
- Interactive mode
- Custom model support

Usage:
```bash
# Single file
python heart_sound_analyzer.py recording.wav

# Directory
python heart_sound_analyzer.py --dir ./heart_sounds/

# Interactive
python heart_sound_analyzer.py --interactive
```

### 3. Updated `cardio_lung/pipeline.py`
**Integration with Streamlit app** - Updated preprocessing to match training exactly
- 3-channel RGB conversion (was 1-channel)
- Correct normalization (/255.0)
- No manual resizing (model has internal Resizing layer)
- Exact mel spectrogram parameters

## Model Classes (from label encoder)

1. **artifact** - Recording artifacts/noise
2. **extrahls** - Extra heart sounds (beyond S1/S2)
3. **extrastole** - Premature heartbeats
4. **murmur** - Heart murmurs (valve issues)
5. **normal** - Normal heart sounds

## Key Differences Fixed

| Aspect | Old Pipeline | Training Pipeline (Correct) |
|--------|-------------|----------------------------|
| Channels | 1 (grayscale) | 3 (RGB via repeat) |
| Normalization | /255.0 | /255.0 ✓ |
| Resize | Manual 128×216 | Model internal 224×224 |
| n_fft | 2048 (default) | 2048 ✓ |
| hop_length | 512 (default) | 512 ✓ |

## Testing

Run end-to-end test:
```bash
python heart_sound_analyzer.py test_audio.wav
```

Or test in Python:
```python
from heart_classifier import HeartSoundClassifier

classifier = HeartSoundClassifier(
    'models/heart_specialist_efficientnetv2_improved.keras',
    'models/heart_label_encoder.joblib'
)

result = classifier.predict('heart_sound.wav')
print(result['predicted_class'], result['confidence'])
```

## Integration

The Streamlit app (`app.py`) now uses the corrected preprocessing pipeline via `cardio_lung/pipeline.py`, ensuring predictions match what the model was trained on.
