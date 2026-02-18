# Quick Start Guide - CardioLung AI Analyzer

## 🚀 Getting Started (5 Minutes)

### Step 1: Install Dependencies
```powershell
# Install all required packages
pip install -r requirements.txt
```

### Step 2: Verify Installation
```powershell
# Run system check
python test_setup.py
```

### Step 3: Get Groq API Key (Optional but Recommended)
1. Visit: https://console.groq.com/keys
2. Sign up for free account
3. Generate API key
4. Set environment variable:
```powershell
$env:GROQ_API_KEY = "your-api-key-here"
```

## 📊 Full Setup (First Time)

### Option A: Run Complete Pipeline (Automated)
```powershell
# This will preprocess data and train both models (1-2 hours)
python run_pipeline.py
```

### Option B: Step-by-Step (Manual Control)

#### 1. Preprocess Data
```powershell
# Process heart sound data
python src/preprocessing/cardio_preprocessing.py

# Process lung sound data
python src/preprocessing/lung_preprocessing.py
```

#### 2. Train Models
```powershell
# Train cardio model (30-45 min)
python src/models/train_cardio.py

# Train lung model (30-45 min)
python src/models/train_lung.py
```

## 🌐 Launch Web Application
```powershell
# Start Streamlit app
streamlit run app.py
```

The app will open at: http://localhost:8501

## 📱 Using the Application

### 1. Home Page
- Overview of features
- Information about heart and lung analysis

### 2. Analysis Page
- Select analysis type (Heart or Lung)
- Upload audio file (.wav, .mp3, .ogg, .flac)
- Click "Analyze Audio"
- View results, confidence scores, and visualizations

### 3. AI Assistant Page
- Chat with AI about your results
- Ask questions about detected conditions
- Get personalized recommendations

### 4. About Page
- Technical details
- Model information
- Disclaimers

## 🎯 Quick Tips

### For Best Results:
1. **Recording Quality**
   - Use quiet environment
   - Good quality microphone/stethoscope
   - Minimize background noise

2. **File Format**
   - WAV format preferred
   - 5-20 seconds duration
   - Sample rate: 22050 Hz or higher

3. **Heart Sounds**
   - Record from multiple chest locations
   - Include several heartbeat cycles
   - Patient should hold breath momentarily

4. **Lung Sounds**
   - Record from back and front of chest
   - Patient should breathe normally
   - Record multiple locations

## 🔧 Troubleshooting

### Models Not Found
```powershell
# Train models first
python run_pipeline.py
```

### Import Errors
```powershell
# Reinstall dependencies
pip install -r requirements.txt --upgrade
```

### Audio Loading Issues
```powershell
# Install ffmpeg for MP3 support
# Windows: choco install ffmpeg
# Or download: https://ffmpeg.org/download.html
```

### Slow Performance
- Enable GPU (install CUDA toolkit)
- Reduce batch size in config.py
- Use smaller models

## 📊 Expected Performance

### Training Time (CPU)
- Cardio preprocessing: 10-15 min
- Lung preprocessing: 20-30 min
- Cardio training: 30-45 min
- Lung training: 30-45 min

### Training Time (GPU)
- Cardio preprocessing: 5-10 min
- Lung preprocessing: 10-15 min
- Cardio training: 10-15 min
- Lung training: 10-15 min

### Inference Time
- Single prediction: 1-3 seconds
- Batch prediction: <1 second per file

## 🎓 Understanding Results

### Confidence Scores
- **>75%**: High confidence (green)
- **50-75%**: Medium confidence (yellow)
- **<50%**: Low confidence (red)

### What to Do
1. **High Confidence + Abnormal**
   - Consult doctor within timeframe specified
   - Share results with healthcare provider
   - Don't panic - this is a screening tool

2. **High Confidence + Normal**
   - Continue healthy lifestyle
   - Regular checkups
   - Monitor for any symptoms

3. **Low Confidence**
   - May need better recording
   - Try different recording position
   - Multiple recordings recommended

## ⚠️ Important Reminders

1. **Not a Diagnosis**
   - This is a screening tool
   - Always consult healthcare professionals
   - Do not self-diagnose or self-medicate

2. **Recording Quality Matters**
   - Poor audio = unreliable results
   - Background noise affects accuracy
   - Follow recording guidelines

3. **Multiple Recordings**
   - Take several recordings
   - Different chest locations
   - Compare results

## 📞 Need Help?

1. Check README.md for detailed documentation
2. Review config.py for settings
3. Run test_setup.py to diagnose issues
4. Check error logs in console

## 🎉 You're Ready!

Start analyzing audio files and get AI-powered health insights!

```powershell
streamlit run app.py
```

---
Built with ❤️ for better health screening
