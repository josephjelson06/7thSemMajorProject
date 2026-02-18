import streamlit as st
from typing import Dict, List

st.set_page_config(page_title="CardioLung Health Advisor", page_icon="💬", layout="centered")

# Simple knowledge base for common heart/lung labels
KB: Dict[str, Dict[str, str]] = {
    "heart": {
        "Normal": "Normal heart sounds typically include S1 and S2 with regular rhythm and no extra murmurs.",
        "Murmur": "Heart murmurs are whooshing sounds caused by turbulent blood flow, often due to valve issues.",
        "Extrasystole": "Extrasystoles are premature heartbeats that can feel like skipped beats. Usually benign but should be evaluated if frequent.",
        "Arrhythmia": "Arrhythmias are irregular heart rhythms that may require monitoring and management depending on type and symptoms.",
    },
    "lung": {
        "Normal": "Normal lung sounds are soft vesicular breath sounds without wheezes or crackles.",
        "Crackle": "Crackles (rales) are popping sounds often associated with fluid in the small airways and can indicate conditions like pneumonia or heart failure.",
        "Wheeze": "Wheezes are musical high-pitched sounds from narrowed airways, commonly seen with asthma or COPD.",
        "Both": "Presence of both crackles and wheezes suggests mixed pathology, potentially airway obstruction with interstitial involvement.",
    },
}

def build_summary(modality: str, label: str, confidence: float = None) -> str:
    base = KB.get(modality.lower(), {}).get(label, None)
    if not base:
        base = (
            "This classification indicates a pattern commonly observed in clinical practice. "
            "Further evaluation depends on symptoms, duration, and risk factors."
        )
    conf_txt = f" with confidence {confidence:.1f}%" if confidence is not None else ""
    # General guidance
    guidance = (
        "\n\nWhat it means:\n- " + base +
        "\n\nNext steps:\n- If you have symptoms (chest pain, shortness of breath, fever), seek medical care."
        "\n- Consider sharing this recording and result with a clinician."
        "\n- This tool is educational only; it is not a medical diagnosis."
    )
    return f"Predicted: {label}{conf_txt}." + guidance

# Minimal chat state
if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("💬 CardioLung Health Advisor")
st.markdown("Enter your analysis result to get a concise explanation and suggested next steps.")

col = st.columns(2)
with col[0]:
    modality = st.radio("Result type", ["heart", "lung"], help="Select which model produced the result")
with col[1]:
    confidence = st.number_input("Confidence (%)", min_value=0.0, max_value=100.0, value=80.0, step=0.1, help="Optional confidence from the model")

label = st.text_input("Predicted label", placeholder="e.g., Normal, Murmur, Crackle, Wheeze")

examples: Dict[str, List[str]] = {
    "heart": ["Normal", "Murmur", "Extrasystole", "Arrhythmia"],
    "lung": ["Normal", "Crackle", "Wheeze", "Both"],
}

with st.expander("Quick-pick labels"):
    cols = st.columns(4)
    for i, ex in enumerate(examples[modality]):
        if cols[i].button(ex):
            label = ex

submit = st.button("Explain", type="primary")

if submit:
    if not label.strip():
        st.warning("Please enter or pick a predicted label.")
    else:
        response = build_summary(modality, label.strip(), confidence)
        st.session_state.messages.append({"role": "user", "content": f"{modality} result: {label} ({confidence:.1f}%)"})
        st.session_state.messages.append({"role": "assistant", "content": response})

# Render chat
for msg in st.session_state.messages:
    align = "left" if msg["role"] == "assistant" else "right"
    with st.chat_message(msg["role"], avatar=("🩺" if msg["role"] == "assistant" else "🧑")):
        st.markdown(msg["content"])