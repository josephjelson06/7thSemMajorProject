import streamlit as st
import os
from cardio_lung.models_loader import load_models
from cardio_lung.pipeline import predict_heart, predict_lung
from cardio_lung.ui import render_probability_chart, show_spectrogram_image

# Page configuration
st.set_page_config(
    page_title="CardioLung Diagnostic System",
    page_icon="🫁",
    layout="wide"
)

@st.cache_resource
def _load_all_models():
    return load_models()

# Main app
def main():
    st.title("🫀🫁 CardioLung Diagnostic System")
    st.markdown("""
    Upload a heart or lung sound recording to get an AI-powered diagnosis.
    The system uses deep learning models trained on medical audio data.
    """)
    
    # Load models
    with st.spinner("Loading AI models..."):
        models, encoders = _load_all_models()
    
    if not models:
        st.error("⚠️ No models found! Please ensure model files are in the 'models' directory.")
        st.info("""
        Expected file structure:
        ```
        models/
        ├── heart_specialist_efficientnetv2_improved.keras
        ├── heart_label_encoder.joblib
        ├── lung_specialist_model.keras
        └── lung_label_encoder.joblib
        ```
        """)
        return
    
    # Sidebar
    st.sidebar.header("📋 Instructions")
    st.sidebar.markdown("""
    1. Select the type of sound (Heart or Lung)
    2. Upload an audio file (.wav, .mp3, .ogg)
    3. Click 'Analyze' to get diagnosis
    
    **Note:** Results are for educational purposes only.
    Always consult a medical professional.
    """)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📁 Upload Audio")
        available_types = []
        if 'heart' in models:
            available_types.append("Heart Sound")
        if 'lung' in models:
            available_types.append("Lung Sound")
        
        if not available_types:
            st.error("No available models loaded. Please add model files under 'models/'.")
            return
        
        sound_type = st.radio("Select sound type:", available_types)
        
        uploaded_file = st.file_uploader(
            "Choose an audio file",
            type=['wav', 'mp3', 'ogg', 'flac'],
            help="Upload a .wav, .mp3, .ogg, or .flac file"
        )
        
        if uploaded_file is not None:
            st.audio(uploaded_file, format='audio/wav')
            
            # Save uploaded file temporarily
            temp_path = f"temp_audio.{uploaded_file.name.split('.')[-1]}"
            with open(temp_path, 'wb') as f:
                f.write(uploaded_file.getbuffer())
    
    with col2:
        st.subheader("🔬 Diagnosis Results")
        
        if uploaded_file is not None:
            analyze_button = st.button("🔍 Analyze Sound", type="primary", use_container_width=True)
            
            if analyze_button:
                try:
                    with st.spinner("Analyzing audio..."):
                        if sound_type == "Heart Sound":
                            if 'heart' not in models:
                                st.error("Heart model not available!")
                            else:
                                label, confidence, all_probs, raw_spec = predict_heart(
                                    temp_path, models['heart'], encoders['heart']
                                )
                                
                                # Display results
                                st.success(f"**Diagnosis:** {label}")
                                st.metric("Confidence", f"{confidence:.2f}%")
                                
                                # Progress bar for confidence
                                st.progress(confidence / 100)
                                
                                render_probability_chart(all_probs, "Heart Class Confidence Distribution")
                                with st.expander("🔍 Heart Mel Spectrogram"):
                                    show_spectrogram_image(raw_spec, "Heart Sound Mel Spectrogram")
                        
                        else:  # Lung Sound
                            if 'lung' not in models:
                                st.error("Lung model not available!")
                            else:
                                label, confidence, all_probs, raw_spec = predict_lung(
                                    temp_path, models['lung'], encoders['lung']
                                )
                                
                                # Display results
                                st.success(f"**Diagnosis:** {label}")
                                st.metric("Confidence", f"{confidence:.2f}%")
                                
                                # Progress bar for confidence
                                st.progress(confidence / 100)
                                
                                render_probability_chart(all_probs, "Lung Class Confidence Distribution")
                                with st.expander("🔍 Lung Mel Spectrogram"):
                                    show_spectrogram_image(raw_spec, "Lung Sound Mel Spectrogram")
                                
                                # Interpretation guide for lung sounds
                                st.info("""
                                **Lung Sound Classifications:**
                                - **Normal:** Healthy breathing sounds
                                - **Crackle:** May indicate fluid in lungs
                                - **Wheeze:** May indicate airway obstruction
                                - **Both:** Presence of both crackles and wheezes
                                """)
                    
                    # Clean up temp file
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                        
                except Exception as e:
                    st.error(f"Error during analysis: {str(e)}")
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
        else:
            st.info("👆 Upload an audio file to begin analysis")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center'>
        <p><strong>⚕️ Medical Disclaimer</strong></p>
        <p>This tool is for educational and research purposes only. 
        It should not be used as a substitute for professional medical advice, diagnosis, or treatment.</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
