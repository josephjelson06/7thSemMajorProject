"""
Configuration file for CardioLung AI Analyzer
Contains all paths, hyperparameters, and settings
"""

import os

# ============================================================================
# PROJECT PATHS
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data paths
CARDIO_DATA_PATH = os.path.join(BASE_DIR, 'Cardio_Data')
LUNG_DATA_PATH = os.path.join(BASE_DIR, 'Lung_Data', 'Data', 'Respiratory_Sound_Database', 'Respiratory_Sound_Database')

# Processed data paths
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'processed_data')
PROCESSED_CARDIO_PATH = os.path.join(PROCESSED_DATA_DIR, 'cardio')
PROCESSED_LUNG_PATH = os.path.join(PROCESSED_DATA_DIR, 'lung')

# Model paths
MODELS_DIR = os.path.join(BASE_DIR, 'models_saved')
CARDIO_MODEL_PATH = os.path.join(MODELS_DIR, 'cardio_model.keras')
LUNG_MODEL_PATH = os.path.join(MODELS_DIR, 'lung_model.keras')
CARDIO_ENCODER_PATH = os.path.join(MODELS_DIR, 'cardio_label_encoder.joblib')
LUNG_ENCODER_PATH = os.path.join(MODELS_DIR, 'lung_label_encoder.joblib')

# ============================================================================
# AUDIO PROCESSING PARAMETERS
# ============================================================================
TARGET_SAMPLE_RATE = 22050
TARGET_DURATION = 5  # seconds
TARGET_SAMPLES = TARGET_SAMPLE_RATE * TARGET_DURATION
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512

# ============================================================================
# MODEL TRAINING PARAMETERS
# ============================================================================
# Cardio Model (EfficientNetV2)
CARDIO_IMG_SIZE = 224
CARDIO_BATCH_SIZE = 32
CARDIO_EPOCHS_INITIAL = 30
CARDIO_EPOCHS_FINETUNE = 30
CARDIO_LEARNING_RATE_INITIAL = 0.001
CARDIO_LEARNING_RATE_FINETUNE = 1e-5
CARDIO_DROPOUT = 0.5
CARDIO_DENSE_UNITS = 256

# Lung Model (CNN)
LUNG_BATCH_SIZE = 32
LUNG_EPOCHS = 30
LUNG_LEARNING_RATE = 0.0001
LUNG_DROPOUT = 0.5
LUNG_DENSE_UNITS = 128

# General
TEST_SIZE = 0.2
VAL_SIZE = 0.2
RANDOM_STATE = 42
EARLY_STOPPING_PATIENCE = 10
REDUCE_LR_PATIENCE = 5

# ============================================================================
# DISEASE INFORMATION DATABASE
# ============================================================================
CARDIO_DISEASE_INFO = {
    'normal': {
        'name': 'Normal Heart Sound',
        'description': 'Your heart sounds are normal with regular rhythm and no abnormalities detected.',
        'severity': 'None',
        'recommendations': [
            'Maintain a healthy lifestyle with regular exercise',
            'Continue eating a balanced diet rich in fruits, vegetables, and whole grains',
            'Regular health check-ups are recommended',
            'Keep monitoring your cardiovascular health'
        ],
        'when_to_see_doctor': 'Routine annual check-ups are sufficient unless you experience new symptoms.'
    },
    'artifact': {
        'name': 'Recording Artifact',
        'description': 'The recording contains artifacts or noise that may affect analysis.',
        'severity': 'N/A',
        'recommendations': [
            'Try recording again in a quiet environment',
            'Ensure proper contact between device and chest',
            'Minimize movement during recording'
        ],
        'when_to_see_doctor': 'N/A - This is a recording quality issue, not a medical condition.'
    },
    'murmur': {
        'name': 'Heart Murmur',
        'description': 'A heart murmur is an unusual sound heard during heartbeat. It can be innocent (harmless) or indicate a heart problem.',
        'severity': 'Mild to Moderate',
        'recommendations': [
            'Consult a cardiologist for proper evaluation',
            'Echocardiogram may be needed to determine the cause',
            'Avoid strenuous activities until cleared by doctor',
            'Monitor for symptoms like chest pain, dizziness, or shortness of breath'
        ],
        'when_to_see_doctor': 'Schedule an appointment with a cardiologist within 1-2 weeks, sooner if experiencing symptoms.'
    },
    'extrasystole': {
        'name': 'Extrasystole (Premature Heartbeat)',
        'description': 'Extra heartbeats that occur earlier than normal. Usually harmless but can indicate underlying heart issues.',
        'severity': 'Mild',
        'recommendations': [
            'Reduce caffeine and alcohol intake',
            'Manage stress through relaxation techniques',
            'Get adequate sleep (7-9 hours)',
            'Avoid smoking and recreational drugs',
            'Regular monitoring by healthcare provider'
        ],
        'when_to_see_doctor': 'See a doctor if experiencing frequent episodes, chest pain, or fainting.'
    },
    'extrahls': {
        'name': 'Extra Heart Sounds',
        'description': 'Additional heart sounds beyond normal S1 and S2. May indicate various cardiac conditions.',
        'severity': 'Moderate',
        'recommendations': [
            'Seek medical evaluation from a cardiologist',
            'May require echocardiogram or ECG',
            'Follow prescribed treatment plan',
            'Monitor blood pressure regularly'
        ],
        'when_to_see_doctor': 'Schedule evaluation with cardiologist within 1 week.'
    }
}

LUNG_DISEASE_INFO = {
    'Normal': {
        'name': 'Normal Breathing',
        'description': 'Your lung sounds are clear with no abnormalities detected. Breathing patterns are normal.',
        'severity': 'None',
        'recommendations': [
            'Continue maintaining good respiratory health',
            'Avoid smoking and secondhand smoke',
            'Exercise regularly to maintain lung capacity',
            'Practice good air quality awareness'
        ],
        'when_to_see_doctor': 'Routine check-ups are sufficient unless you develop respiratory symptoms.'
    },
    'Crackle': {
        'name': 'Crackles (Rales)',
        'description': 'Crackling sounds detected in lungs. These can indicate fluid in airways, pneumonia, bronchitis, or pulmonary fibrosis.',
        'severity': 'Mild to Severe',
        'recommendations': [
            'Seek medical evaluation immediately',
            'May require chest X-ray or CT scan',
            'Stay hydrated',
            'Use prescribed medications as directed',
            'Practice breathing exercises as recommended'
        ],
        'when_to_see_doctor': 'See a doctor within 24-48 hours, or immediately if experiencing difficulty breathing.'
    },
    'Wheeze': {
        'name': 'Wheezing',
        'description': 'Wheezing sounds indicate narrowed airways, commonly associated with asthma, COPD, or allergies.',
        'severity': 'Mild to Severe',
        'recommendations': [
            'Use prescribed inhalers or bronchodilators',
            'Avoid triggers (allergens, smoke, cold air)',
            'Monitor peak flow if you have asthma',
            'Keep emergency inhaler accessible',
            'Consider allergy testing'
        ],
        'when_to_see_doctor': 'See doctor if wheezing is new, worsening, or accompanied by difficulty breathing.'
    },
    'Both': {
        'name': 'Crackles and Wheezes',
        'description': 'Both crackles and wheezes detected, suggesting complex respiratory condition like severe asthma, COPD, or pulmonary edema.',
        'severity': 'Moderate to Severe',
        'recommendations': [
            'Seek immediate medical attention',
            'May require hospitalization or intensive treatment',
            'Use prescribed medications exactly as directed',
            'Oxygen therapy may be needed',
            'Follow up closely with pulmonologist'
        ],
        'when_to_see_doctor': 'Seek medical attention immediately, consider emergency room if breathing difficulty is severe.'
    }
}

# ============================================================================
# LLM SETTINGS
# ============================================================================
# Using Groq API (free tier available) - https://groq.com/
LLM_PROVIDER = 'gemini'  # Options: 'groq', 'ollama', 'openai'
LLM_MODEL = 'gemini-1.5-pro'
LLM_TEMPERATURE = 0.7
LLM_MAX_TOKENS = 1000

# Groq API key - users need to set this as environment variable
# Get free API key from: https://console.groq.com/keys
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY', 'AIzaSyBjHDeAYcDDyxz96NDF5e62ou5y5PAe7cU')

# ============================================================================
# STREAMLIT APP SETTINGS
# ============================================================================
APP_TITLE = "CardioLung AI Analyzer"
APP_ICON = "🫁❤️"
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Allowed audio formats
ALLOWED_EXTENSIONS = ['.wav', '.mp3', '.ogg', '.flac']
MAX_FILE_SIZE_MB = 10

# ============================================================================
# VISUALIZATION SETTINGS
# ============================================================================
PLOT_STYLE = 'seaborn-v0_8-darkgrid'
FIGURE_SIZE = (12, 6)
DPI = 100
