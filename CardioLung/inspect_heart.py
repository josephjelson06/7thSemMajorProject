import tensorflow as tf
from pathlib import Path

print("=" * 60)
print("HEART MODEL INSPECTION")
print("=" * 60)

base_path = Path("models")
heart_models = [
    "heart_specialist_efficientnetv2_improved.keras",
    "heart_specialist_efficientnetv2.keras",
    "heart_specialist_model.keras"
]

print(f"\nTensorFlow Version: {tf.__version__}\n")

for model_name in heart_models:
    model_path = base_path / model_name
    print(f"\n{'='*60}")
    print(f"Attempting to load: {model_name}")
    print(f"{'='*60}")
    
    if not model_path.exists():
        print(f"❌ File not found: {model_path}")
        continue
    
    # Try standard load
    try:
        print("\n🔍 Attempt 1: Standard load...")
        model = tf.keras.models.load_model(model_path)
        print("✅ Loaded successfully!")
        print(f"\nModel Input Shape: {model.input_shape}")
        print(f"Model Output Shape: {model.output_shape}")
        print("\n--- Model Summary ---")
        model.summary(line_length=80)
        del model
        continue
    except Exception as e:
        print(f"❌ Standard load failed: {str(e)[:200]}")
    
    # Try compile=False
    try:
        print("\n🔍 Attempt 2: Load with compile=False...")
        model = tf.keras.models.load_model(model_path, compile=False)
        print("✅ Loaded successfully!")
        print(f"\nModel Input Shape: {model.input_shape}")
        print(f"Model Output Shape: {model.output_shape}")
        print("\n--- Model Summary ---")
        model.summary(line_length=80)
        del model
        continue
    except Exception as e:
        print(f"❌ compile=False load failed: {str(e)[:200]}")
    
    print(f"\n⚠️ Could not load {model_name} with any method.\n")

print("\n" + "="*60)
print("INSPECTION COMPLETE")
print("="*60)
