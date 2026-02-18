# CardioLung Diagnostic System

A Streamlit app to analyze heart and lung sounds using deep learning models.

## Folder Structure
```
CardioLung/
├── app.py
├── requirements.txt
├── README.md
└── models/
    ├── heart_specialist_efficientnetv2_improved.keras         (optional)
    ├── heart_label_encoder.joblib                             (optional)
    ├── lung_specialist_model.keras                            (optional)
    └── lung_label_encoder.joblib                              (optional)
```

If you do not yet have trained model files, the app will start but show a message indicating models are missing.

## Setup (Windows, PowerShell)
1. Create and activate a virtual environment (recommended):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

3. Place your trained models and encoders in the `models/` folder with these filenames (or adjust paths in `app.py`):
- `models/heart_specialist_efficientnetv2_improved.keras`
- `models/heart_label_encoder.joblib`
- `models/lung_specialist_model.keras`
- `models/lung_label_encoder.joblib`

Encoders are typically `sklearn.preprocessing.LabelEncoder` objects saved with joblib.

4. Run the app:
```powershell
streamlit run app.py
```

## Usage
- Select sound type (Heart or Lung)
- Upload an audio file (`.wav`, `.mp3`, `.ogg`, `.flac`)
- Click Analyze to see predicted class and confidence

## Notes
- TensorFlow CPU builds are installed by default on Windows. For GPU, ensure a compatible CUDA stack and install appropriate wheels.
- Results are for educational purposes only. Always consult a medical professional.
