"""
Heart Sound Classifier - Reverse Engineered from Training Notebook
Uses the same preprocessing pipeline as the training notebook to ensure compatibility.
"""

import os
import numpy as np
import librosa
import joblib
import tensorflow as tf
from pathlib import Path
import matplotlib.pyplot as plt

class HeartSoundClassifier:
    """
    Heart sound classifier using EfficientNetV2 trained model.
    Preprocessing matches the training pipeline exactly.
    """
    
    def __init__(self, model_path, encoder_path):
        """
        Initialize classifier with trained model and label encoder.
        
        Args:
            model_path: Path to the .keras model file
            encoder_path: Path to the .joblib label encoder file
        """
        print("Loading heart sound classifier...")
        self.model = tf.keras.models.load_model(model_path, compile=False)
        self.label_encoder = joblib.load(encoder_path)
        self.classes = self.label_encoder.classes_
        print(f"✅ Model loaded. Classes: {list(self.classes)}")
        print(f"   Model expects input shape: {self.model.input_shape}")
    
    def preprocess_audio(self, audio_path, target_sr=22050, n_mels=128, target_duration=5):
        """
        Preprocess audio file to match training pipeline.
        
        Training pipeline steps:
        1. Load audio at 22050 Hz
        2. Pad/trim to 5 seconds
        3. Generate mel spectrogram (128 mel bins)
        4. Convert to 3-channel (RGB) by repeating
        5. Normalize to [0, 1]
        
        Args:
            audio_path: Path to audio file
            target_sr: Target sample rate (22050 Hz from training)
            n_mels: Number of mel frequency bins (128 from training)
            target_duration: Duration in seconds (5s from training)
        
        Returns:
            Preprocessed spectrogram ready for model input
        """
        print(f"\nPreprocessing: {Path(audio_path).name}")
        
        # Load audio
        y, sr = librosa.load(audio_path, sr=target_sr)
        target_samples = target_sr * target_duration
        
        # Pad or trim to exactly 5 seconds
        if len(y) < target_samples:
            y = np.pad(y, (0, target_samples - len(y)), mode='constant')
        else:
            y = y[:target_samples]
        
        print(f"  - Audio duration: {target_duration}s at {target_sr}Hz")
        
        # Generate mel spectrogram (matches training)
        mel_spec = librosa.feature.melspectrogram(
            y=y, 
            sr=sr, 
            n_mels=n_mels,
            n_fft=2048,
            hop_length=512
        )
        
        # Convert to log scale (dB)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        print(f"  - Mel spectrogram shape: {mel_spec_db.shape}")
        
        # Add channel dimension and repeat to 3 channels (RGB)
        # Training: X = np.repeat(X, 3, axis=-1)
        mel_spec_3ch = np.repeat(mel_spec_db[..., np.newaxis], 3, axis=-1)
        
        # Normalize to [0, 1] (matches training)
        # Training: X_train = X_train.astype('float32') / 255.0
        mel_spec_norm = mel_spec_3ch.astype('float32') / 255.0
        
        # Add batch dimension
        mel_spec_batch = np.expand_dims(mel_spec_norm, axis=0)
        
        print(f"  - Preprocessed shape: {mel_spec_batch.shape}")
        
        return mel_spec_batch, mel_spec_db
    
    def predict(self, audio_path, show_viz=True):
        """
        Predict heart sound class from audio file.
        
        Args:
            audio_path: Path to audio file (.wav, .mp3, etc.)
            show_viz: Whether to display visualization
        
        Returns:
            Dictionary with prediction results
        """
        # Preprocess audio
        spectrogram, raw_spec = self.preprocess_audio(audio_path)
        
        # Predict
        print("\n🔍 Running prediction...")
        predictions = self.model.predict(spectrogram, verbose=0)
        
        # Get results
        pred_idx = np.argmax(predictions[0])
        pred_label = self.label_encoder.inverse_transform([pred_idx])[0]
        confidence = predictions[0][pred_idx] * 100
        
        # All class probabilities
        all_probs = {
            self.label_encoder.inverse_transform([i])[0]: float(predictions[0][i] * 100)
            for i in range(len(predictions[0]))
        }
        
        result = {
            'predicted_class': pred_label,
            'confidence': confidence,
            'all_probabilities': all_probs,
            'raw_predictions': predictions[0],
            'spectrogram': raw_spec
        }
        
        # Display results
        print(f"\n{'='*60}")
        print(f"PREDICTION RESULT")
        print(f"{'='*60}")
        print(f"🫀 Predicted Class: {pred_label.upper()}")
        print(f"📊 Confidence: {confidence:.2f}%")
        print(f"\nAll class probabilities:")
        for class_name, prob in sorted(all_probs.items(), key=lambda x: -x[1]):
            print(f"  {class_name:15s}: {prob:6.2f}%  {'█' * int(prob/2)}")
        
        # Visualization
        if show_viz:
            self._visualize_prediction(audio_path, raw_spec, result)
        
        return result
    
    def _visualize_prediction(self, audio_path, spectrogram, result):
        """Create visualization of prediction."""
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # Plot mel spectrogram
        ax1 = axes[0]
        img = librosa.display.specshow(
            spectrogram,
            sr=22050,
            hop_length=512,
            x_axis='time',
            y_axis='mel',
            cmap='magma',
            ax=ax1
        )
        ax1.set_title(f'Mel Spectrogram: {Path(audio_path).name}', fontsize=14, fontweight='bold')
        plt.colorbar(img, ax=ax1, format='%+2.0f dB')
        
        # Plot probability distribution
        ax2 = axes[1]
        probs = result['all_probabilities']
        classes = list(probs.keys())
        values = list(probs.values())
        
        colors = ['#2ecc71' if c == result['predicted_class'] else '#3498db' for c in classes]
        bars = ax2.barh(classes, values, color=colors)
        ax2.set_xlabel('Confidence (%)', fontsize=12)
        ax2.set_title('Class Probabilities', fontsize=14, fontweight='bold')
        ax2.set_xlim(0, 100)
        
        # Add value labels
        for bar, val in zip(bars, values):
            ax2.text(val + 2, bar.get_y() + bar.get_height()/2, 
                    f'{val:.1f}%', va='center', fontsize=10)
        
        plt.tight_layout()
        plt.show()
    
    def predict_batch(self, audio_files):
        """
        Predict multiple audio files.
        
        Args:
            audio_files: List of audio file paths
        
        Returns:
            List of prediction results
        """
        results = []
        for audio_file in audio_files:
            result = self.predict(audio_file, show_viz=False)
            results.append(result)
        return results
    
    def get_class_descriptions(self):
        """Get medical descriptions for each class."""
        descriptions = {
            'normal': 'Normal heart sounds (S1 and S2) with regular rhythm.',
            'murmur': 'Heart murmur - whooshing sound from turbulent blood flow, often valve-related.',
            'extrastole': 'Extrasystole - premature heartbeat, feels like skipped beat.',
            'extrahls': 'Extra heart sounds - additional sounds beyond normal S1/S2.',
            'artifact': 'Recording artifact - background noise or non-cardiac sounds.'
        }
        return {cls: descriptions.get(cls, 'No description available.') 
                for cls in self.classes}


def main():
    """Example usage of the heart sound classifier."""
    
    # Paths (adjust to your setup)
    MODEL_PATH = "models/heart_specialist_efficientnetv2_improved.keras"
    ENCODER_PATH = "models/heart_label_encoder.joblib"
    
    # Initialize classifier
    classifier = HeartSoundClassifier(MODEL_PATH, ENCODER_PATH)
    
    # Show class descriptions
    print("\n" + "="*60)
    print("AVAILABLE CLASSES")
    print("="*60)
    for cls, desc in classifier.get_class_descriptions().items():
        print(f"\n{cls.upper():15s}: {desc}")
    
    # Example: Predict a single audio file
    # Replace with actual audio file path
    test_audio = input("\n\nEnter path to heart sound audio file (or press Enter to skip): ").strip()
    
    if test_audio and os.path.exists(test_audio):
        result = classifier.predict(test_audio, show_viz=True)
        
        # Access results
        print(f"\n\nDetailed results:")
        print(f"  Predicted: {result['predicted_class']}")
        print(f"  Confidence: {result['confidence']:.2f}%")
        print(f"  Raw predictions shape: {result['raw_predictions'].shape}")
    else:
        print("No audio file provided. Exiting.")


if __name__ == "__main__":
    main()
