"""
Quick test script to verify installation and model predictions
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import tensorflow as tf


def check_dependencies():
    """Check if all dependencies are installed"""
    print("Checking dependencies...")
    
    try:
        import librosa
        print("✅ librosa installed")
    except ImportError:
        print("❌ librosa not installed")
        return False
    
    try:
        import sklearn
        print("✅ scikit-learn installed")
    except ImportError:
        print("❌ scikit-learn not installed")
        return False
    
    try:
        import streamlit
        print("✅ streamlit installed")
    except ImportError:
        print("❌ streamlit not installed")
        return False
    
    try:
        import plotly
        print("✅ plotly installed")
    except ImportError:
        print("❌ plotly not installed")
        return False
    
    print(f"✅ TensorFlow {tf.__version__} installed")
    
    # Check for GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✅ GPU detected: {len(gpus)} device(s)")
    else:
        print("⚠️  No GPU detected - training will use CPU (slower)")
    
    return True


def check_data():
    """Check if data files exist"""
    print("\nChecking data files...")
    
    import config
    
    # Check cardio data
    if os.path.exists(config.CARDIO_DATA_PATH):
        print(f"✅ Cardio data found at: {config.CARDIO_DATA_PATH}")
    else:
        print(f"❌ Cardio data not found at: {config.CARDIO_DATA_PATH}")
    
    # Check lung data
    if os.path.exists(config.LUNG_DATA_PATH):
        print(f"✅ Lung data found at: {config.LUNG_DATA_PATH}")
    else:
        print(f"❌ Lung data not found at: {config.LUNG_DATA_PATH}")
    
    # Check for audio files
    try:
        cardio_set_a = os.path.join(config.CARDIO_DATA_PATH, 'set_a')
        if os.path.exists(cardio_set_a):
            wav_files = [f for f in os.listdir(cardio_set_a) if f.endswith('.wav')]
            print(f"✅ Found {len(wav_files)} WAV files in cardio set_a")
    except Exception as e:
        print(f"⚠️  Could not count cardio files: {e}")
    
    try:
        lung_audio = os.path.join(config.LUNG_DATA_PATH, 'audio_and_txt_files')
        if os.path.exists(lung_audio):
            wav_files = [f for f in os.listdir(lung_audio) if f.endswith('.wav')]
            print(f"✅ Found {len(wav_files)} WAV files in lung data")
    except Exception as e:
        print(f"⚠️  Could not count lung files: {e}")


def check_models():
    """Check if trained models exist"""
    print("\nChecking trained models...")
    
    import config
    
    if os.path.exists(config.CARDIO_MODEL_PATH):
        print(f"✅ Cardio model found: {config.CARDIO_MODEL_PATH}")
    else:
        print(f"⚠️  Cardio model not found - needs training")
    
    if os.path.exists(config.LUNG_MODEL_PATH):
        print(f"✅ Lung model found: {config.LUNG_MODEL_PATH}")
    else:
        print(f"⚠️  Lung model not found - needs training")
    
    if os.path.exists(config.CARDIO_ENCODER_PATH):
        print(f"✅ Cardio encoder found")
    else:
        print(f"⚠️  Cardio encoder not found - needs training")
    
    if os.path.exists(config.LUNG_ENCODER_PATH):
        print(f"✅ Lung encoder found")
    else:
        print(f"⚠️  Lung encoder not found - needs training")


def test_model_loading():
    """Test loading models"""
    print("\nTesting model loading...")
    
    import config
    
    try:
        if os.path.exists(config.CARDIO_MODEL_PATH):
            model = tf.keras.models.load_model(config.CARDIO_MODEL_PATH)
            print(f"✅ Cardio model loaded successfully")
            print(f"   Input shape: {model.input_shape}")
            print(f"   Output shape: {model.output_shape}")
        else:
            print("⚠️  Cardio model not available for testing")
    except Exception as e:
        print(f"❌ Error loading cardio model: {e}")
    
    try:
        if os.path.exists(config.LUNG_MODEL_PATH):
            model = tf.keras.models.load_model(config.LUNG_MODEL_PATH)
            print(f"✅ Lung model loaded successfully")
            print(f"   Input shape: {model.input_shape}")
            print(f"   Output shape: {model.output_shape}")
        else:
            print("⚠️  Lung model not available for testing")
    except Exception as e:
        print(f"❌ Error loading lung model: {e}")


def test_prediction():
    """Test making a prediction"""
    print("\nTesting prediction pipeline...")
    
    import config
    
    # Check if models exist
    if not (os.path.exists(config.CARDIO_MODEL_PATH) or os.path.exists(config.LUNG_MODEL_PATH)):
        print("⚠️  No trained models found - skipping prediction test")
        print("   Run 'python run_pipeline.py' to train models")
        return
    
    try:
        from src.inference.predictor import CardioPredictor, LungPredictor
        
        if os.path.exists(config.CARDIO_MODEL_PATH):
            print("Testing cardio predictor...")
            predictor = CardioPredictor()
            print("✅ Cardio predictor initialized successfully")
        
        if os.path.exists(config.LUNG_MODEL_PATH):
            print("Testing lung predictor...")
            predictor = LungPredictor()
            print("✅ Lung predictor initialized successfully")
        
    except Exception as e:
        print(f"❌ Error testing prediction: {e}")


def main():
    """Run all checks"""
    print("=" * 80)
    print("  CardioLung AI Analyzer - System Check")
    print("=" * 80)
    
    # Check dependencies
    if not check_dependencies():
        print("\n❌ Please install missing dependencies:")
        print("   pip install -r requirements.txt")
        return
    
    # Check data
    check_data()
    
    # Check models
    check_models()
    
    # Test model loading
    test_model_loading()
    
    # Test prediction
    test_prediction()
    
    print("\n" + "=" * 80)
    print("  System Check Complete")
    print("=" * 80)
    
    print("\nNext steps:")
    print("1. If models are not trained: python run_pipeline.py")
    print("2. To start the web app: streamlit run app.py")
    print("3. To preprocess only: python src/preprocessing/cardio_preprocessing.py")
    print("4. To train only: python src/models/train_cardio.py")


if __name__ == '__main__':
    main()
