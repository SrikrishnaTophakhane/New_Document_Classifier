import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import easyocr
import re # Import Regex for pattern matching

# --- 1. SETUP ---
@st.cache_resource
def load_classifier_model():
    # Load your trained model
    model = tf.keras.models.load_model('id_card_classifier.keras')
    return model

@st.cache_resource
def load_ocr():
    # Load EasyOCR (English)
    return easyocr.Reader(['en'])

with st.spinner('Loading AI Models...'):
    model = load_classifier_model()
    reader = load_ocr()

CLASS_NAMES = ['Adhar card', 'Pan card', 'other']

# --- 2. INTELLIGENT FUNCTIONS ---

def verify_identity(image_array, visual_prediction):
    """
    Checks OCR text to confirm or correct the Visual AI.
    Returns: (Final Class Name, Detected Text String, specific_override_flag)
    """
    # Read text
    results = reader.readtext(image_array, detail=0)
    detected_text_list = results # Keep list for display
    detected_text_str = " ".join(results).lower() # Join for searching
    
    # Define Keywords
    dl_keywords = ['driving', 'licence', 'license', 'union of india', 'motor', 'transport']
    pan_keywords = ['income', 'tax', 'permanent', 'account', 'number', 'dept']
    
    # 1. Check for Driving License
    for word in dl_keywords:
        if word in detected_text_str:
            return "Driving License", detected_text_list, True

    # 2. Check for Pan Verification
    if visual_prediction == "Pan card":
        matches = sum(1 for word in pan_keywords if word in detected_text_str)
        if matches > 0:
            return "Pan card", detected_text_list, False
        
    # Default: Trust the Visual AI
    return visual_prediction, detected_text_list, False

def extract_details(text_list, doc_type):
    """
    Extracts ID Numbers and Dates using Regex patterns.
    """
    full_text = " ".join(text_list)
    extracted_data = {}

    # Common Date Pattern (DD/MM/YYYY)
    date_pattern = r"\d{2}/\d{2}/\d{4}"
    dates = re.findall(date_pattern, full_text)
    if dates:
        extracted_data["Dates Found"] = dates

    # Specific ID Patterns
    if doc_type == "Pan card":
        # Pan Pattern: 5 Letters, 4 Digits, 1 Letter (e.g., ABCDE1234F)
        pan_pattern = r"[A-Z]{5}[0-9]{4}[A-Z]"
        pan_ids = re.findall(pan_pattern, full_text.upper())
        if pan_ids:
            extracted_data["PAN Number"] = pan_ids[0]

    elif doc_type == "Adhar card":
        # Adhar Pattern: 12 Digits (often XXXX XXXX XXXX)
        # We look for 4 digits space 4 digits space 4 digits
        adhar_pattern = r"\d{4}\s\d{4}\s\d{4}"
        adhar_ids = re.findall(adhar_pattern, full_text)
        if adhar_ids:
            extracted_data["Adhar Number"] = adhar_ids[0]
            
    elif doc_type == "Driving License":
        # DLs vary, but often look like MH01 201100... or MH-01...
        # We look for typical state codes (MH, DL, KA) followed by numbers
        dl_pattern = r"[A-Z]{2}[- ]?\d{2}[- ]?\d{4,}"
        dl_ids = re.findall(dl_pattern, full_text.upper())
        if dl_ids:
            extracted_data["DL Number"] = dl_ids[0]

    return extracted_data

# --- 3. UI DESIGN ---
st.title("🆔 Document Analyzer")
st.markdown("---")

file = st.file_uploader("Upload Document", type=["jpg", "png", "jpeg"])

if file is not None:
    image = Image.open(file).convert("RGB")
    
    # Layout: Image on Left, Results on Right
    col1, col2 = st.columns([1, 1.5])
    
    with col1:
        st.image(image, caption='Uploaded Document', use_column_width=True)

    with col2:
        # --- PHASE 1: VISUAL SCAN ---
        size = (224, 224)
        # Fix 1: Basic Resize to match training
        resized_image = image.resize(size)
        img_array = np.asarray(resized_image)
        img_array = np.expand_dims(img_array, axis=0) 

        prediction = model.predict(img_array)
        score = prediction[0]
        class_index = np.argmax(prediction)
        visual_class = CLASS_NAMES[class_index]
        confidence = np.max(score) * 100

        # --- PHASE 2: OCR VERIFICATION ---
        # Convert full image to array for OCR
        full_img_array = np.asarray(image)
        final_class, ocr_text_list, overridden = verify_identity(full_img_array, visual_class)

        # --- DISPLAY FINAL HEADER ---
        if overridden:
            st.warning(f"Note: Visual Scan thought '{visual_class}', but OCR corrected it.")
            st.markdown(f"## ✅ Result: **{final_class}**")
        else:
            st.markdown(f"## ✅ Result: **{final_class}**")
            st.caption(f"Confidence: {confidence:.2f}%")

        # --- PHASE 3: DATA EXTRACTION ---
        st.markdown("### 📄 Extracted Details")
        
        details = extract_details(ocr_text_list, final_class)
        
        if details:
            for key, value in details.items():
                st.info(f"**{key}:** {value}")
        else:
            st.text("Could not auto-extract ID number. Text is below.")

        with st.expander("Show Full Raw Text"):
            for line in ocr_text_list:
                st.write(line)