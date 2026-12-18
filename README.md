# 🤟 Sign Language Recognition (ASL alphabet)

Deep Learning final project - **Epsilon AI Diploma**
Main course repo: [PASTE THE LINK OF THE MAIN EPSILON AI REPO HERE](https://github.com/huss0123/sign-language-recognition)

## Problem
Recognize the ASL alphabet letter (A-Y, without J) from a 28x28 grayscale hand image.

## Dataset
Sign Language MNIST - https://www.kaggle.com/datasets/datamunge/sign-language-mnist

## Models compared
ANN (baseline), Basic CNN, Improved CNN (BatchNorm + Dropout + Augmentation), Tuned CNN (final), MobileNetV2 transfer learning.

## Files
| File | Purpose |
|---|---|
| `Sign_Language_Recognition_Final_Project.ipynb` | full notebook: EDA, models, experiments, evaluation |
| `app.py` | Streamlit web app |
| `sign_cnn.keras` | trained final model |
| `label_map.json` | index -> letter map |
| `sample_images/` | one test image per letter for the app |
| `requirements.txt` | app dependencies |

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Live app
<PASTE [THE STREAMLIT LINK HERE](https://hussein-sign-language-recognition.streamlit.app/)>
