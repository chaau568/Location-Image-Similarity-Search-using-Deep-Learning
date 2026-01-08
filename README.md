# Location Image Similarity Search using Machine Learning

This project is a local Streamlit web application that allows users to upload an image and find the **most similar locations** based on visual similarity using a deep learning model.

---

## Project Overview

- CNN model (ResNet-based) is used to extract image features
- Feature vectors are indexed using **Annoy**
- Similarity search is performed using vector distance
- Results are displayed via **Streamlit UI**

---

## Problem Statement

Searching for similar images by comparing raw pixels is inefficient and inaccurate, especially for large image datasets.  
This project aims to solve this problem by leveraging **deep learning–based feature extraction** and **approximate nearest neighbor search** to efficiently retrieve visually similar landmark images.

---

## Features

- Upload an image
- Extract deep features using a CNN model
- Search for visually similar images using Annoy
- Display the most similar locations with distance scores

---

## Tech Stack

- Python
- TensorFlow / Keras
- Annoy
- Streamlit
- OpenCV
- NumPy

---

## Dataset

The model was trained on images from **18 famous locations**, such as:

- Venezuela Angel Falls
- The Blue Grotto
- Taj Mahal
- Stonehenge
- Statue Of Liberty
- Santorini
- Roman Colosseum
- Pyramids Of Giza
- Niagara Falls
- Machu Pichu
- Himalaya
- Great Wall Of China
- Giant's Causeway
- Eiffel Tower
- Christ the Reedemer Statue
- Chich-n Itz
- Burj Khalifa
- Antarctica

**Dataset images are NOT included in this repository** due to size limitations.

---

## Model & Index Files

**Due to GitHub file size limitations, trained models and Annoy indexes are not included**

---

## My Responsibility

This project was developed by myself and a friend. My roles were:

- Initial data verification and processing
- Model training and evaluation
- Feature extraction and similarity finding
- UI development using Streamlit
- Debugging and production preparation

**My friend and I worked together collaboratively, with me usually initiating the ideas and carrying out the implementation**

---

## Challenges & What I Learned

### Challenges

1. The original dataset structure could not be directly used with `ImageDataGenerator` because the test folder was not properly formatted.
2. Training a CNN model from scratch resulted in poor performance and slow convergence.
3. Selecting an appropriate model architecture required multiple experiments and metric comparisons.
4. Searching similar images directly from folders was too slow for real-time usage.
5. Path mismatches occurred between the Annoy index metadata and the local project directory structure.

---

### What I Learned

1. **Transfer Learning & Fine-Tuning**

   - Learned how to freeze all layers except the final pooling layers to adapt a pretrained model to a new dataset
   - Understood when and how to unfreeze layers to fine-tune the entire network for better performance

2. **Model Evaluation**

   - Gained a basic understanding of evaluation metrics such as Accuracy, Loss, Precision, Recall, F1-Score, ROC Curve, and mAP
   - Learned how to analyze these metrics to detect overfitting and underfitting

3. **Image Similarity Search**

   - Understood how AnnoyIndex works by storing feature vectors extracted from trained models
   - Learned how vector-based similarity search is significantly faster than brute-force image comparison

4. **Practical Engineering Skills**
   - Solved path-mapping issues by creating a consistent mapping between Annoy index metadata and local image directories
   - Learned how to design an ML project that is reproducible and suitable for deployment

---

## How to Run

1.Download Dataset
Please download the dataset manually from Google Drive:

**Google Drive Link:**  
https://drive.google.com/drive/folders/10_MmTWNiNY81fLH78lN4eYfb6XS6R5dE?usp=sharing

After downloading, extract the images into the following directory:

```text
data/images/
```

2.Download Model, Annoy and Index
Please download the model, annoy and index manually from Google Drive:

- model_cnn.h5
- image_features_GAP.ann
- image_meta_GAP_fixed.pkl

**Google Drive Link:**
https://drive.google.com/drive/folders/1eO2PMM0iNVTy_qV6btve_xrL0v6Jvjac?usp=sharing

After downloading, extract the images into the following directory:

```text
model/
```

3. Install Libraries
   pip install -r requirements.txt

4. Run Streamlit
   streamlit run app.py

```

```
