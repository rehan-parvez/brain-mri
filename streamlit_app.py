"""Online version of the four-class brain MRI classifier (research/education only)."""
import os
import urllib.request
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf

# EDIT THIS LINE: paste the download link of your model from GitHub Releases.
MODEL_URL = "PASTE_YOUR_MODEL_LINK_HERE"

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "brain_tumor_mri_best_model.keras"))
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]  # same order as training
LABELS = {"glioma": "Glioma", "meningioma": "Meningioma",
          "notumor": "No tumor class", "pituitary": "Pituitary tumor"}


@st.cache_resource(show_spinner="Loading the model (the first time takes a few minutes)...")
def load_model():
    if not MODEL_PATH.exists():
        if not MODEL_URL.startswith("https://"):
            st.error("The model link is not set. Edit MODEL_URL in streamlit_app.py.")
            st.stop()
        part = MODEL_PATH.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, part)
        part.replace(MODEL_PATH)
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


st.set_page_config(page_title="Brain MRI Classifier")
st.title("Brain MRI Classifier")
st.warning("**Research and study use only. This is not a diagnosis.** A radiologist must read any "
           "real scan. Do not upload images that show a name or other personal details.")
model = load_model()
file = st.file_uploader("Upload one brain MRI slice", type=["jpg", "jpeg", "png", "bmp"],
                        max_upload_size=10)

if file:
    try:
        image = tf.io.decode_image(file.getvalue(), channels=3, expand_animations=False)
    except tf.errors.InvalidArgumentError:
        st.error("The image file could not be read. It may be damaged.")
        st.stop()
    image = tf.cast(tf.image.resize(image, [224, 224], antialias=True), tf.float32)
    pixels = image.numpy()
    if np.mean(pixels.max(axis=-1) - pixels.min(axis=-1)) > 12:
        st.error("This looks like a color picture, not an MRI slice.")
        st.stop()

    batch = tf.keras.applications.vgg16.preprocess_input(image[tf.newaxis, ...])
    scores = model.predict(batch, verbose=0)[0]
    order = np.argsort(scores)[::-1]
    top = order[0]

    st.image(file.getvalue(), width=340)
    st.subheader(f"Model output: {LABELS[CLASS_NAMES[top]]}")
    if scores[top] < 0.60:
        st.warning("Low model score. Treat this result as uncertain.")
    if CLASS_NAMES[top] == "notumor":
        st.warning("This does **not** rule out a tumor. On the test set, this model put 34 of 400 "
                   "gliomas and 7 of 400 meningiomas in the no-tumor class.")
    for i in order:
        st.progress(float(scores[i]), text=f"{LABELS[CLASS_NAMES[i]]}: {scores[i] * 100:.2f}%")
    st.caption("Scores are not calibrated probabilities of disease. VGG16 test accuracy: 93.5% "
               "(glioma recall 78.3%). The model knows only these four classes.")
