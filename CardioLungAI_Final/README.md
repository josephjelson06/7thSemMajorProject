# 🫁❤️ CardioLung AI Analyzer

An advanced AI-powered health screening tool for analyzing heart and lung sounds. This comprehensive application uses deep learning models to detect cardiovascular and respiratory conditions from audio recordings, with an integrated LLM assistant for detailed health information and recommendations.

## 🌟 Features

### 🔬 Advanced Audio Analysis
- **Heart Sound Classification**: Detects normal heart sounds, murmurs, extrasystoles, and extra heart sounds
- **Lung Sound Classification**: Identifies normal breathing, crackles, wheezes, and combined abnormalities
- **High Accuracy**: Uses EfficientNetV2 for cardiac analysis and custom CNN for respiratory analysis
- **Confidence Scores**: Provides probability distributions for all possible conditions

### 🤖 AI-Powered Assistant
- **Natural Language Interaction**: Chat with an AI assistant about your results
- **Detailed Explanations**: Get comprehensive information about detected conditions
- **Personalized Recommendations**: Receive tailored health advice and next steps
- **Powered by Groq**: Uses state-of-the-art LLM for accurate medical information

### 📊 Rich Visualizations
- **Audio Waveform Analysis**: Visual representation of audio signals
- **Mel Spectrogram Display**: Frequency analysis of sounds
- **Confidence Charts**: Interactive bar charts showing prediction probabilities
- **Training Metrics**: View model performance and confusion matrices

### 🎨 User-Friendly Interface
- **Streamlit Web App**: Clean, intuitive interface
- **Drag-and-Drop Upload**: Easy file uploading
- **Real-time Analysis**: Fast prediction results
- **Mobile Responsive**: Works on various devices

## 🏗️ Project Structure

```
CardioLung_AI_Analyzer/
├── config.py                          # Configuration and settings
├── app.py                             # Streamlit web application
├── requirements.txt                   # Python dependencies
├── README.md                          # This file
│
├── src/                               # Source code modules
│   ├── preprocessing/                 # Data preprocessing
│   │   ├── __init__.py
│   │   ├── cardio_preprocessing.py   # Heart sound preprocessing
│   │   └── lung_preprocessing.py     # Lung sound preprocessing
│   │
│   ├── models/                        # Model training
│   │   ├── train_cardio.py           # Train heart sound model
│   │   └── train_lung.py             # Train lung sound model
│   │
│   ├── inference/                     # Prediction and inference
│   │   ├── __init__.py
│   │   ├── predictor.py              # Model prediction classes
│   │   └── llm_assistant.py          # LLM integration
│   │
│   └── utils/                         # Utility functions
│       ├── __init__.py
│       ├── audio_utils.py            # Audio processing utilities
│       └── file_utils.py             # File handling utilities
│
├── Cardio_Data/                       # Heart sound dataset
│   ├── set_a/
│   ├── set_b/
│   └── *.csv
│
├── Lung_Data/                         # Respiratory sound dataset
│   └── Data/
│       └── Respiratory_Sound_Database/
│
├── processed_data/                    # Processed spectrograms
│   ├── cardio/
│   └── lung/
│
├── models_saved/                      # Trained models
│   ├── cardio_model.keras
│   ├── lung_model.keras
│   ├── cardio_label_encoder.joblib
│   └── lung_label_encoder.joblib
│
└── uploads/                           # Temporary uploaded files
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager
- 4GB+ RAM recommended
- GPU (optional, but recommended for training)

### Installation

1. **Clone or navigate to the project directory**
```bash
cd "c:\Users\josep\Downloads\New Try"
```

2. **Create a virtual environment** (recommended)
```bash
python -m venv venv
.\venv\Scripts\activate  # On Windows
# source venv/bin/activate  # On Linux/Mac
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Set up Groq API Key** (optional, for AI assistant)
   - Get a free API key from: https://console.groq.com/keys
   - Set as environment variable:
   ```bash
   # Windows PowerShell
   $env:GROQ_API_KEY = "your-api-key-here"
   
   # Or create a .env file in the project root
   GROQ_API_KEY=your-api-key-here
   ```

## 📚 Usage Guide

### Step 1: Preprocess Data

Process the raw audio files into spectrograms for training:

```bash
# Preprocess cardio data
python src/preprocessing/cardio_preprocessing.py

# Preprocess lung data
python src/preprocessing/lung_preprocessing.py
```

This will:
- Load audio files from the respective datasets
- Extract mel spectrograms
- Apply data augmentation
- Save processed data to `processed_data/` folder

### Step 2: Train Models

Train the deep learning models:

```bash
# Train cardio model (EfficientNetV2)
python src/models/train_cardio.py

# Train lung model (CNN)
python src/models/train_lung.py
```

Training includes:
- Data splitting (train/val/test)
- Model architecture building
- Training with early stopping and learning rate reduction
- Model evaluation and metrics visualization
- Saving trained models to `models_saved/`

**Note**: Training may take 30-60 minutes depending on your hardware. GPU is recommended.

### Step 3: Run the Web Application

Launch the Streamlit app:

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

### Step 4: Analyze Audio Files

1. **Navigate to the Analysis page**
2. **Select analysis type** (Heart or Lung)
3. **Upload an audio file** (.wav, .mp3, .ogg, or .flac)
4. **Click "Analyze Audio"**
5. **View results** including:
   - Predicted condition
   - Confidence scores
   - Audio visualizations
   - Disease information
   - Recommendations

### Step 5: Chat with AI Assistant

1. **Go to AI Assistant page**
2. **Ask questions** about your results
3. **Get detailed information** and recommendations

## 🎯 Model Details

### Heart Sound Model (Cardio)

- **Architecture**: EfficientNetV2-B0 (Transfer Learning)
- **Input**: 224x224x3 RGB mel spectrograms
- **Classes**: 
  - Normal
  - Murmur
  - Extrasystole
  - Extra Heart Sounds (extrahls)
  - Artifact
- **Training Strategy**: 
  - Phase 1: Train top layers
  - Phase 2: Fine-tune partial model
- **Augmentation**: Random flip, rotation

### Lung Sound Model (Respiratory)

- **Architecture**: Custom 4-layer CNN
- **Input**: 128x216x1 grayscale mel spectrograms
- **Classes**:
  - Normal
  - Crackle
  - Wheeze
  - Both (Crackle + Wheeze)
- **Features**: BatchNormalization, Dropout for regularization
- **Augmentation**: Time stretch, pitch shift, noise injection

## 🔧 Configuration

Edit `config.py` to customize:

- **Data paths**: Location of datasets and processed data
- **Model hyperparameters**: Learning rates, batch sizes, epochs
- **Audio processing**: Sample rate, duration, mel bands
- **LLM settings**: Model selection, temperature, max tokens
- **App settings**: File size limits, allowed formats

## 📊 Dataset Information

### Cardio Dataset
- Source: PhysioNet/CinC Challenge
- Files: WAV format, 5-20 seconds
- Labels: Extracted from filenames and CSV files
- Classes: 5 categories

### Lung Dataset
- Source: ICBHI Respiratory Sound Database
- Files: WAV format with annotation TXT files
- Labels: Crackles and wheezes marked in annotations
- Classes: 4 categories

## 🤝 Contributing

This is a complete, production-ready implementation. To extend:

1. **Add new models**: Create new trainer classes in `src/models/`
2. **Enhance preprocessing**: Modify audio_utils.py for new features
3. **Improve UI**: Edit app.py for additional visualizations
4. **Integrate new LLMs**: Update llm_assistant.py

## ⚠️ Important Disclaimers

1. **Medical Disclaimer**: 
   - This is a SCREENING TOOL, not a diagnostic device
   - NOT a substitute for professional medical advice
   - Always consult qualified healthcare professionals
   - Do not make medical decisions based solely on these results

2. **Accuracy Limitations**:
   - Model performance depends on recording quality
   - Background noise can affect predictions
   - Different recording devices may yield different results

3. **Data Privacy**:
   - Audio files are processed locally
   - No data is stored permanently
   - LLM queries are sent to Groq API (if enabled)

## 🛠️ Troubleshooting

### Common Issues

**1. Module not found errors**
```bash
# Ensure you're in the project root and all packages are installed
pip install -r requirements.txt
```

**2. Model not found errors**
```bash
# Train models first
python src/models/train_cardio.py
python src/models/train_lung.py
```

**3. Audio loading errors**
```bash
# Install ffmpeg for MP3 support
# Windows: choco install ffmpeg
# Or download from: https://ffmpeg.org/download.html
```

**4. TensorFlow GPU issues**
```bash
# Install CUDA-enabled TensorFlow
pip install tensorflow[and-cuda]
```

**5. LLM not working**
```bash
# Set API key
$env:GROQ_API_KEY = "your-key"
# Or enter in the app sidebar
```

## 📈 Performance Optimization

### For Training
- Use GPU for faster training (10-20x speedup)
- Adjust batch size based on available RAM
- Enable mixed precision training for newer GPUs

### For Inference
- Models are cached in memory for faster predictions
- Preprocessing is optimized for speed
- Consider model quantization for deployment

## 🔮 Future Enhancements

Potential improvements:
- [ ] Additional disease categories
- [ ] Real-time audio recording in the app
- [ ] Multi-language support
- [ ] Mobile app version
- [ ] Integration with electronic health records
- [ ] Batch processing for multiple files
- [ ] Advanced ensemble models
- [ ] Explainable AI visualizations (Grad-CAM)

## 📄 License

This project is for educational and research purposes. Consult legal and medical professionals before any clinical use.

## 🙏 Acknowledgments

- PhysioNet for the cardiac sound database
- ICBHI for the respiratory sound database
- TensorFlow and Keras teams
- Groq for LLM API access
- Streamlit for the amazing web framework

## 📧 Support

For issues, questions, or contributions:
- Check the troubleshooting section
- Review the code documentation
- Consult the configuration file

---

**Built with ❤️ by a Data Scientist with AI Engineering skills**

*Remember: This tool assists in health screening but never replaces professional medical care.*
