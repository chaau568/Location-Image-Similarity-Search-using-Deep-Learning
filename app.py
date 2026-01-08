import streamlit as st
import numpy as np
import pickle
from PIL import Image
import tensorflow as tf
preprocess_input = tf.keras.applications.resnet50.preprocess_input
from annoy import AnnoyIndex

# ======================
# Load Feature Extractor
# ======================
@st.cache_resource
def load_feature_extractor():
    cnn_model = tf.keras.models.load_model("model/model_cnn.h5")

    feature_extractor = tf.keras.models.Model(
        inputs=cnn_model.input,
        outputs=cnn_model.layers[-3].output 
    )
    return feature_extractor

feature_extractor = load_feature_extractor()

# ======================
# Load Annoy Index
# ======================
@st.cache_resource
def load_annoy():
    index = AnnoyIndex(2048, 'angular')
    index.load("model/image_features_GAP.ann")
    return index

annoy_index = load_annoy()

# ======================
# Load Metadata
# ======================
with open("model/image_meta_GAP_fixed.pkl", "rb") as f:
    metadata = pickle.load(f)

image_paths = metadata["image_paths"]
image_classes = metadata["image_classes"]

# ======================
# Feature Extraction
# ======================
def extract_feature(img: Image.Image):
    img = img.resize((224, 224))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    feature = feature_extractor.predict(img_array)
    feature = feature.flatten()
    feature = feature / np.linalg.norm(feature) 

    return feature

# ======================
# Streamlit UI
# ======================
st.title("Location Image Similarity Search using Deep Learning")
st.write("Upload an image to find the nearest location.")

st.info("This model was trained using images from multiple famous landmarks around the world.")
unique_locations = sorted(set(image_classes))

with st.expander(f"Locations used for training ({len(unique_locations)} places)"):
    for i, loc in enumerate(unique_locations, 1):
        st.write(f"{i}. {loc}")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Query Image", width=300)

    with st.spinner("Searching..."):
        query_vector = extract_feature(img)
        indices, distances = annoy_index.get_nns_by_vector(
            query_vector,
            10,
            include_distances=True
        )

    MAX_DISTANCE = 0.5

    filtered = [
        (idx, dist)
        for idx, dist in zip(indices, distances)
        if dist <= MAX_DISTANCE
    ][:5]

    if not filtered:
        st.warning("ไม่พบภาพที่ใกล้เคียงตามเกณฑ์ที่กำหนด")
    else:
        st.subheader("Top Similar Locations")

        cols = st.columns(len(filtered))

        for col, (idx, dist) in zip(cols, filtered):
            result_img = Image.open(image_paths[idx])
            col.image(result_img, caption=image_classes[idx])
            col.write(f"Distance: {dist:.4f}")

