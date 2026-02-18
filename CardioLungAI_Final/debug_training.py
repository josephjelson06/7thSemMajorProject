import os
import sys
import numpy as np

print(">>> 1. Checking Environment...")
print(f"Current Directory: {os.getcwd()}")

# Check paths
processed_path = os.path.join("processed_data", "cardio")
if not os.path.exists(processed_path):
    print(f"ERROR: Path not found: {processed_path}")
    print("Run 'python src/preprocessing/cardio_preprocessing.py' first.")
    sys.exit(1)

files = [f for f in os.listdir(processed_path) if f.endswith('.npy')]
print(f">>> 2. Checking Data: Found {len(files)} .npy files in {processed_path}")

if len(files) == 0:
    print("ERROR: No data found! The folder is empty.")
    sys.exit(1)

# Check Data Format
print(">>> 3. Verifying Data Format...")
try:
    sample_file = os.path.join(processed_path, files[0])
    data = np.load(sample_file, allow_pickle=True).item()
    print(f"Sample loaded keys: {data.keys()}")
    if 'mel' not in data or 'wavelet' not in data or 'mfcc' not in data:
        print("ERROR: Data is missing keys! Did you run the NEW preprocessing?")
        sys.exit(1)
    print("Data format looks correct (Mel + Wavelet + MFCC).")
except Exception as e:
    print(f"ERROR reading .npy file: {e}")
    sys.exit(1)

# Try Importing Trainer
print(">>> 4. Importing Trainer...")
try:
    from src.models.train_cardio import CardioModelTrainer
    print("Import successful.")
except ImportError as e:
    print(f"ERROR: Could not import trainer. {e}")
    sys.exit(1)

print(">>> 5. Starting Training (Test Run)...")
trainer = CardioModelTrainer()
# We will just try to load data, not train fully, to see if it crashes
try:
    X_train, X_val, X_test, y_train, y_val, y_test = trainer.prepare_data()
    print(f"Data Prepared Successfully!")
    print(f"Training Samples: {len(y_train)}")
    print("If you see this, the data loading is working. The issue was likely in the main() execution.")
except Exception as e:
    print(f"CRASH during prepare_data: {e}")
    import traceback
    traceback.print_exc()