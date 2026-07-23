import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
model = tf.keras.models.load_model('skin_cancer_model.keras')
def preprocess_image(image):
    image = image.resize((128, 128))
    image = np.array(image) / 255.0
    if image.shape[-1] == 4:  # handle RGBA images
        image = image[..., :3]
    image = np.expand_dims(image, axis=0)
    return image

def predict_image(image):
    processed_image = preprocess_image(image)
    prediction = model.predict(processed_image)[0][0]
    return prediction
st.set_page_config(page_title="Skin Cancer Detection", layout="centered")
st.title("🩺 Skin Cancer (Melanoma) Detection")
st.markdown("Upload a **skin lesion image** to detect whether it's likely to be **melanoma (cancerous)** or **non-cancerous**.")

uploaded_file = st.file_uploader("📁 Upload Image", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='🖼️ Uploaded Image', use_container_width=True)

    if st.button("🔍 Diagnose"):
        prediction = predict_image(image)

        if prediction >= 0.5:
            st.error(f"⚠️ **Melanoma Detected**\n\n🧠 Confidence: **{prediction * 100:.2f}%**")
            st.markdown(
                """
                ### 🔎 Recommendation:
                Please consult a **dermatologist** as soon as possible.
                - You can search for nearby dermatologists [here](https://www.google.com/maps/search/dermatologist+near+me) 🌐
                - Early diagnosis can save lives.
                """
            )
        else:
            st.success(f"✅ **Non-Cancerous**\n\n🧠 Confidence: **{(1 - prediction) * 100:.2f}%**")
            st.markdown("Continue monitoring and consider regular checkups with a dermatologist.")
            st.markdown("All clear for now — but your skin deserves regular care. Prevention is the best protection.")

