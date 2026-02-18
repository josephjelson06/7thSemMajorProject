"""
Complete pipeline script to run preprocessing and training for both models
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.preprocessing.cardio_preprocessing import CardioDataProcessor
from src.preprocessing.lung_preprocessing import LungDataProcessor
from src.models.train_cardio import CardioModelTrainer
from src.models.train_lung import LungModelTrainer


def print_banner(text):
    """Print a formatted banner"""
    print("\n" + "=" * 80)
    print(f"  {text}")
    print("=" * 80 + "\n")


def main():
    """Run complete pipeline"""
    
    print_banner("CardioLung AI Analyzer - Complete Pipeline")
    
    print("""
This script will:
1. Preprocess cardio (heart sound) data
2. Preprocess lung (respiratory sound) data  
3. Train cardio model using EfficientNetV2
4. Train lung model using custom CNN

This process may take 1-2 hours depending on your hardware.
GPU is highly recommended for training.
    """)
    
    response = input("Do you want to continue? (yes/no): ")
    if response.lower() not in ['yes', 'y']:
        print("Pipeline cancelled.")
        return
    
    try:
        # Step 1: Preprocess Cardio Data
        print_banner("STEP 1/4: Processing Cardio Data")
        cardio_processor = CardioDataProcessor()
        cardio_processor.process_dataset(augment=True)
        
        # Step 2: Preprocess Lung Data
        print_banner("STEP 2/4: Processing Lung Data")
        lung_processor = LungDataProcessor()
        lung_processor.process_dataset(augment=True)
        
        # Step 3: Train Cardio Model
        print_banner("STEP 3/4: Training Cardio Model")
        cardio_trainer = CardioModelTrainer()
        cardio_trainer.train(plot_results=True)  # Set to True if you want plots
        
        # Step 4: Train Lung Model
        print_banner("STEP 4/4: Training Lung Model")
        lung_trainer = LungModelTrainer()
        lung_trainer.train(plot_results=True)  # Set to True if you want plots
        
        print_banner("PIPELINE COMPLETE!")
        print("""
✅ All steps completed successfully!

Next steps:
1. Run the Streamlit app: streamlit run app.py
2. Upload audio files for analysis
3. Get AI-powered health insights

Models saved to: models_saved/
- cardio_model.keras
- lung_model.keras
- cardio_label_encoder.joblib
- lung_label_encoder.joblib
        """)
        
    except Exception as e:
        print(f"\n❌ Error during pipeline execution: {str(e)}")
        print("\nPlease check:")
        print("1. Data files are in correct locations (Cardio_Data/ and Lung_Data/)")
        print("2. All dependencies are installed (pip install -r requirements.txt)")
        print("3. Sufficient disk space for processed data and models")
        raise


if __name__ == '__main__':
    main()
