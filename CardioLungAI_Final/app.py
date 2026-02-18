"""
CardioLung AI Analyzer - Streamlit Web Application
Advanced health screening tool for heart and lung sounds
"""

import streamlit as st
import os
import sys
import numpy as np
import tempfile
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from src.inference.predictor import CardioPredictor, LungPredictor
from src.inference.llm_assistant import get_llm_assistant, LLMAssistant
# UPDATED IMPORTS FOR MULTI-VIEW
from src.utils.audio_utils import (
    load_and_preprocess_audio, 
    extract_mel_spectrogram, 
    extract_wavelet_scalogram, 
    extract_mfcc
)
from src.utils.file_utils import is_valid_audio_file


# Page configuration
st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon=config.APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded"
)


# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 1rem 0;
    }
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 10px;
        border: 2px solid #667eea;
        background-color: #f8f9fa;
        margin: 1rem 0;
    }
    .confidence-high {
        color: #28a745;
        font-weight: bold;
    }
    .confidence-medium {
        color: #ffc107;
        font-weight: bold;
    }
    .confidence-low {
        color: #dc3545;
        font-weight: bold;
    }
    .disease-info {
        background-color: #e7f3ff;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #2196F3;
        margin: 1rem 0;
    }
    .recommendations {
        background-color: #f0f9ff;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #00bcd4;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #ffc107;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
if 'prediction_made' not in st.session_state:
    st.session_state.prediction_made = False
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'prediction_result' not in st.session_state:
    st.session_state.prediction_result = None
if 'model_type' not in st.session_state:
    st.session_state.model_type = None


@st.cache_resource
def load_predictors():
    """Load models (cached)"""
    try:
        cardio_predictor = CardioPredictor()
        lung_predictor = LungPredictor()
        return cardio_predictor, lung_predictor, None
    except Exception as e:
        return None, None, str(e)


@st.cache_resource
def load_llm():
    """Load LLM assistant (cached)"""
    return get_llm_assistant()


def get_confidence_class(confidence):
    """Get CSS class based on confidence level"""
    if confidence >= 0.75:
        return "confidence-high"
    elif confidence >= 0.50:
        return "confidence-medium"
    else:
        return "confidence-low"


def plot_spectrogram(audio_path):
    """
    Plot Multi-View Analysis (Waveform + Mel + Wavelet + MFCC)
    Updated for the new Multi-View Fusion Architecture
    """
    audio, sr = load_and_preprocess_audio(audio_path)
    
    # Extract all 3 views to show the user what the AI is seeing
    mel_spec = extract_mel_spectrogram(audio, sr)
    wavelet = extract_wavelet_scalogram(audio, sr)
    mfcc = extract_mfcc(audio, sr)
    
    # Create subplots (4 rows now!)
    fig = make_subplots(
        rows=4, cols=1,
        subplot_titles=(
            '1. Audio Waveform (Raw Sound)', 
            '2. Mel Spectrogram (Frequency Patterns)', 
            '3. Wavelet Scalogram (Time-Localization - Good for Clicks/Crackles)', 
            '4. MFCC (Texture/Timbre)'
        ),
        vertical_spacing=0.12,
        row_heights=[0.15, 0.35, 0.35, 0.15]
    )
    
    # 1. Waveform
    time = np.linspace(0, len(audio) / sr, len(audio))
    fig.add_trace(
        go.Scatter(x=time, y=audio, name='Waveform', line=dict(color='#667eea')),
        row=1, col=1
    )
    
    # 2. Mel Spectrogram
    fig.add_trace(
        go.Heatmap(z=mel_spec, colorscale='Viridis', name='Mel Spec'),
        row=2, col=1
    )
    
    # 3. Wavelet Scalogram (The new "Medical" view)
    fig.add_trace(
        go.Heatmap(z=wavelet, colorscale='Cividis', name='Wavelet'),
        row=3, col=1
    )
    
    # 4. MFCC
    fig.add_trace(
        go.Heatmap(z=mfcc, colorscale='Magma', name='MFCC'),
        row=4, col=1
    )
    
    fig.update_layout(height=1000, showlegend=False, title_text="Multi-View Audio Analysis")
    return fig


def plot_confidence_chart(predictions_dict):
    """Plot confidence scores as a bar chart"""
    sorted_preds = sorted(predictions_dict.items(), key=lambda x: x[1], reverse=True)
    classes = [item[0] for item in sorted_preds]
    confidences = [item[1] * 100 for item in sorted_preds]
    
    fig = go.Figure(data=[
        go.Bar(
            x=confidences,
            y=classes,
            orientation='h',
            marker=dict(
                color=confidences,
                colorscale='RdYlGn',
                showscale=True,
                colorbar=dict(title="Confidence %")
            )
        )
    ])
    
    fig.update_layout(
        title="Prediction Confidence Scores",
        xaxis_title="Confidence (%)",
        yaxis_title="Condition",
        height=400
    )
    
    return fig


def main():
    """Main application"""
    
    # Header
    st.markdown('<h1 class="main-header">🫁❤ CardioLung AI Analyzer</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Advanced AI-powered screening for heart and respiratory conditions</p>',
        unsafe_allow_html=True
    )
    
    # Load models
    with st.spinner("Loading AI models..."):
        cardio_predictor, lung_predictor, error = load_predictors()
    
    if error:
        st.error(f"❌ Error loading models: {error}")
        st.info("Please ensure models are trained first. Run preprocessing and training scripts.")
        st.stop()
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/000000/stethoscope.png", width=80)
        st.title("Navigation")
        
        page = st.radio(
            "Select Page:",
            ["🏠 Home", "🔬 Analysis", "💬 AI Assistant", "ℹ About"]
        )
        
        st.markdown("---")
        st.markdown("### ⚙ Settings")
        
        # --- UPDATED FOR GEMINI ---
        api_key = st.text_input(
            "Gemini API Key (Optional)",
            type="password",
            help="Enter your Google Gemini API key. Get one free at https://aistudio.google.com/app/apikey"
        )
        
        if api_key:
            os.environ['GEMINI_API_KEY'] = api_key
            # Correctly reload the singleton
            import src.inference.llm_assistant as llm_module
            # Reset the singleton to None first
            llm_module._llm_assistant = None 
            # Re-initialize using the factory function, which handles the class instantiation
            llm_module.get_llm_assistant(api_key=api_key)
            st.success("✅ Gemini Key set!")
        # ---------------------------
        
        st.markdown("---")
        st.markdown("### 📊 Quick Stats")
        st.metric("Supported Formats", "WAV, MP3, OGG")
        st.metric("Max File Size", f"{config.MAX_FILE_SIZE_MB} MB")
        
        st.markdown("---")
        st.markdown("### ⚠ Disclaimer")
        st.warning(
            "This is a screening tool, not a diagnostic device. "
            "Always consult healthcare professionals for medical advice."
        )
    
    # Main content
    if page == "🏠 Home":
        show_home_page()
    elif page == "🔬 Analysis":
        show_analysis_page(cardio_predictor, lung_predictor)
    elif page == "💬 AI Assistant":
        show_chat_page()
    elif page == "ℹ About":
        show_about_page()


def show_home_page():
    """Home page"""
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🫀 Heart Sound Analysis")
        st.markdown("""
        Upload your heart sound recording to detect:
        - *Normal* heart sounds
        - *Murmurs* (abnormal heart sounds)
        - *Extrasystoles* (irregular heartbeats)
        - *Extra heart sounds*
        - *Recording artifacts*
        """)
        st.info("💡 *Tip:* Use a digital stethoscope or smartphone app to record heart sounds")
    
    with col2:
        st.markdown("### 🫁 Lung Sound Analysis")
        st.markdown("""
        Upload your respiratory sound recording to detect:
        - *Normal* breathing
        - *Crackles* (fluid in airways)
        - *Wheezes* (narrowed airways)
        - *Both* crackles and wheezes
        """)
        st.info("💡 *Tip:* Record breathing sounds from multiple chest locations")
    
    st.markdown("---")
    st.markdown("### 🚀 How It Works")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("#### 1️⃣ Upload")
        st.markdown("Upload your audio file (.wav or .mp3)")
    with col2:
        st.markdown("#### 2️⃣ Analyze")
        st.markdown("AI analyzes the audio patterns")
    with col3:
        st.markdown("#### 3️⃣ Results")
        st.markdown("Get predictions with confidence scores")
    with col4:
        st.markdown("#### 4️⃣ Consult")
        st.markdown("Chat with AI for more information")
    
    st.markdown("---")
    st.success("👈 Navigate to *Analysis* to start screening your audio files!")


def show_analysis_page(cardio_predictor, lung_predictor):
    """Analysis page"""
    st.markdown("## 🔬 Audio Analysis")
    
    # Model type selection
    model_type = st.radio(
        "Select Analysis Type:",
        ["🫀 Heart Sound Analysis", "🫁 Lung Sound Analysis"],
        horizontal=True
    )
    
    st.session_state.model_type = "cardio" if "Heart" in model_type else "lung"
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload Audio File",
        type=['wav', 'mp3', 'ogg', 'flac'],
        help=f"Maximum file size: {config.MAX_FILE_SIZE_MB}MB"
    )
    
    if uploaded_file is not None:
        # Check file size
        file_size_mb = uploaded_file.size / (1024 * 1024)
        if file_size_mb > config.MAX_FILE_SIZE_MB:
            st.error(f"❌ File too large! Maximum size is {config.MAX_FILE_SIZE_MB}MB")
            return
        
        # Save temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name
        
        # Display audio player
        st.audio(uploaded_file, format='audio/wav')
        
        # Analyze button
        if st.button("🔍 Analyze Audio", type="primary"):
            with st.spinner("Analyzing audio... This may take a moment..."):
                try:
                    # Make prediction
                    if st.session_state.model_type == "cardio":
                        result = cardio_predictor.predict(tmp_path)
                    else:
                        result = lung_predictor.predict(tmp_path)
                    
                    st.session_state.prediction_result = result
                    st.session_state.prediction_made = True
                    
                    # Display results
                    display_prediction_results(result, tmp_path, st.session_state.model_type)
                    
                except Exception as e:
                    st.error(f"❌ Error during analysis: {str(e)}")
                    # For debugging
                    import traceback
                    st.text(traceback.format_exc())
                finally:
                    # Cleanup
                    try:
                        os.unlink(tmp_path)
                    except:
                        pass
        
        # Show previous results if available
        elif st.session_state.prediction_made and st.session_state.prediction_result:
            display_prediction_results(
                st.session_state.prediction_result,
                tmp_path,
                st.session_state.model_type
            )


def display_prediction_results(result, audio_path, model_type):
    """Display prediction results"""
    st.markdown("---")
    st.markdown("## 📊 Analysis Results")
    
    predicted_class = result['predicted_class']
    confidence = result['confidence']
    disease_info = result['disease_info']
    
    # Main prediction
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
        st.markdown(f"### Detected Condition: *{predicted_class}*")
        conf_class = get_confidence_class(confidence)
        st.markdown(
            f'<p class="{conf_class}">Confidence: {confidence:.1%}</p>',
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        # Severity indicator
        severity = disease_info.get('severity', 'Unknown')
        if 'None' in severity or 'Normal' in predicted_class:
            st.success(f"✅ Severity: {severity}")
        elif 'Mild' in severity:
            st.info(f"ℹ Severity: {severity}")
        elif 'Moderate' in severity:
            st.warning(f"⚠ Severity: {severity}")
        else:
            st.error(f"🚨 Severity: {severity}")
    
    # Visualizations
    tab1, tab2, tab3 = st.tabs(["📈 Confidence Scores", "🎵 Multi-View Analysis", "📋 Details"])
    
    with tab1:
        fig = plot_confidence_chart(result['all_predictions'])
        st.plotly_chart(fig, use_container_width=True)
        
        # Top 3 predictions
        st.markdown("#### Top 3 Predictions:")
        for i, (cls, conf) in enumerate(result['top_3_predictions'], 1):
            st.write(f"{i}. *{cls}*: {conf:.1%}")
    
    with tab2:
        try:
            # THIS NOW SHOWS 4 CHARTS (Multi-View)
            fig = plot_spectrogram(audio_path)
            st.plotly_chart(fig, use_container_width=True, height=1000)
        except Exception as e:
            st.error(f"Could not display spectrogram: {str(e)}")
    
    with tab3:
        # Disease information
        st.markdown('<div class="disease-info">', unsafe_allow_html=True)
        st.markdown(f"### 📖 About {disease_info['name']}")
        st.markdown(disease_info['description'])
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Recommendations
        st.markdown('<div class="recommendations">', unsafe_allow_html=True)
        st.markdown("### 💊 Recommendations")
        for rec in disease_info.get('recommendations', []):
            st.markdown(f"- {rec}")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # When to see doctor
        st.markdown('<div class="warning-box">', unsafe_allow_html=True)
        st.markdown("### 👨‍⚕ When to See a Doctor")
        st.markdown(disease_info.get('when_to_see_doctor', 'Consult your healthcare provider'))
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Get AI insights
    st.markdown("---")
    st.markdown("## 🤖 AI-Generated Insights")
    
    llm = load_llm()
    
    if llm.is_available():
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📚 Get Detailed Explanation"):
                with st.spinner("Generating explanation..."):
                    explanation = llm.get_disease_explanation(
                        predicted_class, disease_info, model_type
                    )
                    st.markdown(explanation)
        
        with col2:
            if st.button("💡 Get Personalized Recommendations"):
                with st.spinner("Generating recommendations..."):
                    recommendations = llm.get_recommendations(
                        predicted_class, disease_info, model_type
                    )
                    st.markdown(recommendations)
    else:
        st.info("💡 Set your Gemini API key in the sidebar to get AI-powered insights!")


def show_chat_page():
    """Chat page"""
    st.markdown("## 💬 AI Health Assistant")
    
    llm = load_llm()
    
    if not llm.is_available():
        st.warning("⚠ AI Assistant is not available. Please set your Gemini API key in the sidebar.")
        st.info("Get a free API key at: https://aistudio.google.com/app/apikey")
        return
    
    if not st.session_state.prediction_made:
        st.info("ℹ Please analyze an audio file first to get personalized assistance.")
        return
    
    # Display chat history
    st.markdown("### 💭 Conversation")
    
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask me anything about your results..."):
        # Add user message
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                context = {
                    'disease_name': st.session_state.prediction_result['predicted_class'],
                    'disease_info': st.session_state.prediction_result['disease_info'],
                    'model_type': st.session_state.model_type
                }
                response = llm.chat(prompt, context)
                st.markdown(response)
        
        # Add assistant message
        st.session_state.chat_history.append({"role": "assistant", "content": response})


def show_about_page():
    """About page"""
    st.markdown("## ℹ About CardioLung AI Analyzer")
    
    st.markdown("""
    ### 🎯 Mission
    CardioLung AI Analyzer is an advanced health screening tool that uses artificial intelligence 
    to analyze heart and lung sounds, providing early detection of potential health issues.
    
    ### 🧠 Technology
    - *Deep Learning Models*: 
        - *Cardio*: Multi-View Fusion (Mel Spec + Wavelet + MFCC) with 3-Head CNN
        - *Lung*: Custom CNN (Single View)
    - *Audio Processing*: Advanced mel spectrogram & Wavelet analysis
    - *AI Assistant*: Powered by Google Gemini for natural language interactions
    
    ### 📊 Capabilities
    
    *Heart Sound Analysis:*
    - Normal heart sounds
    - Heart murmurs
    - Irregular rhythms (extrasystoles)
    - Extra heart sounds
    
    *Lung Sound Analysis:*
    - Normal breathing
    - Crackles (pulmonary fluid)
    - Wheezes (airway obstruction)
    - Combined abnormalities
    
    ### ⚠ Important Disclaimer
    This tool is designed for *screening purposes only* and should not replace professional 
    medical diagnosis. Always consult with qualified healthcare professionals for:
    - Accurate diagnosis
    - Treatment recommendations
    - Medical decisions
    - Health concerns
    
    ### 👥 Credits
    Developed with expertise in:
    - Data Science
    - AI Engineering
    - Medical Audio Analysis
    - Healthcare Technology
    """)
    
    st.markdown("---")
    st.markdown("### 🔬 Model Performance")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Heart Sound Model")
        st.metric("Architecture", "Multi-View Fusion CNN")
        st.metric("Input Views", "3 (Mel, Wavelet, MFCC)")
        st.metric("Classes", "5")
    
    with col2:
        st.markdown("#### Lung Sound Model")
        st.metric("Architecture", "Custom CNN")
        st.metric("Input Views", "1 (Mel Spectrogram)")
        st.metric("Classes", "4")


if __name__ == "__main__":
    main()