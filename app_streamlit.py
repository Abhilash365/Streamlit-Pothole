import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import io

# --- 1. CONFIGURATION ---
CLASS_LABELS = ["Pothole", "Manhole", "Normal"]
IMG_SHAPE = 299
MODEL_V3_PATH = "InceptionV3_3_class_pothole_manhole_E20_LR-5.keras"
MODEL_IRV2_PATH = "InceptionResNetV2_3_class_pothole_manhole_E20_LR-5.keras"

# --- Inject CSS for Custom Button Color ---
# We will make the button blue (or primary color) using custom CSS
st.markdown("""
<style>
/* Targets the primary button class in Streamlit */
div.stButton button {
    background-color: #007bff; /* Bright Blue */
    color: white;              /* White text */
    border-radius: 8px;        /* Rounded corners */
    border: none;              /* Remove default border */
    font-size: 16px;           /* Larger text */
    padding: 10px 24px;        /* Better padding */
    transition: all 0.2s;      /* Smooth hover effect */
}
div.stButton button:hover {
    background-color: #0056b3; /* Darker blue on hover */
}
</style>
""", unsafe_allow_html=True)


# --- 2. MODEL LOADING (Using cache) ---

@st.cache_resource
def load_ensemble_models():
    """Loads both Keras models into memory using Streamlit caching."""
    try:
        model_v3 = load_model(MODEL_V3_PATH)
        model_irv2 = load_model(MODEL_IRV2_PATH)
        return model_v3, model_irv2
    except Exception as e:
        st.error(f"FATAL ERROR: Could not load one or both models. Details: {e}")
        return None, None

model_v3, model_irv2 = load_ensemble_models()

# --- 3. PREPROCESSING & ENSEMBLE LOGIC (No change to logic) ---

def preprocess_image(image_file):
    image = image_file.convert("RGB")
    image = image.resize((IMG_SHAPE, IMG_SHAPE))
    image_array = np.array(image, dtype=np.float32)
    image_array = image_array / 255.0
    return np.expand_dims(image_array, axis=0)

def get_ensemble_prediction(image_array):
    """Averages predictions from both models (Soft Voting)."""
    if model_v3 is None or model_irv2 is None:
        return None
    prob_v3 = model_v3.predict(image_array, verbose=0)
    prob_irv2 = model_irv2.predict(image_array, verbose=0)
    avg_probabilities = (prob_v3 + prob_irv2) / 2
    predicted_index = np.argmax(avg_probabilities, axis=1)[0]
    
    result = {
        "prediction": CLASS_LABELS[predicted_index],
        "confidence": float(avg_probabilities[0][predicted_index] * 100),
        "details": {label: float(avg_probabilities[0][i] * 100) for i, label in enumerate(CLASS_LABELS)}
    }
    return result

# --- 4. STREAMLIT APP INTERFACE (Fixed Layout) ---

st.set_page_config(layout="wide")
st.title("Road Hazard Verification Demo 🚧")
st.markdown("---")

# --- Setup Input Column and Result Column ---
input_col, result_col = st.columns([1, 1])

# --- INPUT COLUMN: Upload and Analyze Button ---
with input_col:
    st.subheader("1. Upload and Analyze")
    
    # Use st.container to group upload and button
    input_container = st.container()
    
    with input_container:
        uploaded_file = st.file_uploader(
            "Upload image (JPG or PNG):",
            type=["jpg", "jpeg", "png"]
        )

        # Center the Analyze button
        col_space_1, col_button, col_space_2 = st.columns([1, 2, 1])
        
        # Prediction and button logic
        if uploaded_file is not None:
            with col_button:
                # FIXED: Removed invalid color parameter
                if st.button('Analyze Hazard', use_container_width=True): 
                    # Clear previous result on new analysis
                    st.session_state['result'] = None
                    with st.spinner('Running ensemble model...'):
                        image = Image.open(uploaded_file)
                        image_array = preprocess_image(image)
                        result = get_ensemble_prediction(image_array)
                        if result:
                            st.session_state['result'] = result
            
            # Display Image Preview
            image = Image.open(uploaded_file)
            st.image(image, caption='Image Preview', width=300) # Fixed size display

# --- RESULT COLUMN: Prediction and Details ---
with result_col:
    st.subheader("2. Classification Results")
    
    if 'result' in st.session_state and st.session_state['result'] is not None:
        result = st.session_state['result']
        
        prediction = result['prediction']
        confidence = result['confidence']
        details = result['details']

        # Conditional color display
        color = 'red' if prediction == 'Pothole' else 'blue' if prediction == 'Manhole' else 'green'
        
        # Display main prediction big and bold
        st.markdown(f"**Prediction:**", unsafe_allow_html=True)
        st.markdown(
            f"<h2 style='color:{color};'>{prediction} ({confidence:.2f}%)</h2>", 
            unsafe_allow_html=True
        )

        # Display Detailed Confidences Table
        st.markdown("### Detailed Confidences")
        df_data = {
            'Hazard Type': details.keys(),
            'Confidence (%)': details.values()
        }
        st.dataframe(df_data, use_container_width=True, hide_index=True)
    else:
        st.info("Upload an image and click 'Analyze Hazard' to view results.")

# --- END OF SCRIPT ---