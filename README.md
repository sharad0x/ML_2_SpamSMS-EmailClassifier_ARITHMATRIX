# Spam SMS / Email Classifier 📧

This repository contains a complete project for classifying SMS and email messages as "Spam" or "Ham" (not spam). It includes the model training notebook, a batch inference script, and an interactive web application built with Streamlit.

## Features

- **Model Training**: A Jupyter Notebook (`.ipynb`) detailing data preprocessing, training, and evaluation of a Naive Bayes classifier.
- **Batch Predictions**: A Python script (`inference.py`) to classify multiple messages from a `.txt` file and generate a visual results grid.
- **Interactive Web App**: A Streamlit application (`app.py`) for real-time classification via text input or file upload.

## Tech Stack

- **Backend**: Python
- **Machine Learning**: Scikit-learn, Pandas, NLTK
- **Web Framework**: Streamlit
- **Data Visualization**: Matplotlib, Seaborn

---

## Application Demo

The Streamlit app provides an intuitive interface for classifying messages in real-time.

<table align="center">
  <tr>
    <td align="center"><b>Text Input Interface</b></td>
    <td align="center"><b>File Upload Interface</b></td>
  </tr>
  <tr>
    <td><img src="demo/demo1.png" alt="Demo of text input" width="100%"></td>
    <td><img src="demo/demo2.png" alt="Demo of file upload" width="100%"></td>
  </tr>
</table>

---

## Model Performance

The model was evaluated on a held-out test set, achieving the following performance:

- **Accuracy**: 97.0%
- **Precision**: 99.1%
- **Recall**: 77.9%
- **F1-Score**: 87.2%
- **AUC Score**: 98.3%

<p align="center">
  <img src="images/confusion_matrix.png" alt="Confusion Matrix" width="45%">
  &nbsp; &nbsp; &nbsp; &nbsp;
  <img src="images/roc_curve.png" alt="ROC Curve" width="45%">
</p>

---

## Setup and Installation

Follow these steps to set up the project locally.

**1. Clone the Repository:**
```bash
git clone https://github.com/sharad0x/ML_2_SpamSMS-EmailClassifier_ARITHMATRIX
cd ML_2_SpamSMS-EmailClassifier_ARITHMATRIX
```

**2. Create a Virtual Environment (Recommended):**
```bash
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
```

**3. Install Dependencies:**
Install all the required libraries from the `requirements.txt` file.
```bash
pip install -r requirements.txt
```

**4. Download NLTK Data:**
The first time you run the app, it will download necessary NLTK resources (`stopwords` and `punkt`). Alternatively, you can run this Python command beforehand:
```python
import nltk; nltk.download('punkt'); nltk.download('stopwords')
```
The model files are already included in the `models/` directory. If you wish to retrain the model, run the `notebooks/Spam_Classifier.ipynb` notebook.

---

## Usage

You can interact with the model in two ways: through the Streamlit web app or the batch inference script.

### 1. Run the Streamlit Web App

This is the easiest way to classify individual messages.

**Command:**
```bash
streamlit run app.py
```
Your web browser will open a new tab with the application running. You can then **type a message** or **upload a `.txt` file** to get an instant prediction.

### 2. Run the Batch Inference Script

This script is ideal for classifying a list of messages at once and saving the results.

**Step 1: Prepare your messages**
- Create a file named `data/inference.txt` in the data/ directory.
- Add your SMS/email messages to this file, with each message as a separate paragraph.

**Step 2: Run the script**
```bash
python inference.py
```
The script will process the first 10 messages from `data/inference.txt`, display a results grid on your screen, and save it as an image file in the `images/` directory.

**Example Output Image:**

<p align="center">
  <img src="images/prediction_results.png" alt="Inference Grid Output" width="80%">
</p>

---

## Repository Structure

```
Spam-Classifier/
├── models/                  # Saved model and vectorizer
│   ├── spam_classifier_model.pkl
│   └── tfidf_vectorizer.pkl
├── images/                  # Performance plots
│   ├── confusion_matrix.png
|   ├── prediction_results.png
│   └── roc_curve.png
├── notebooks/               # Jupyter Notebook for training
│   └── Spam_Classifier.ipynb
├── data/                    # Data used for training and testing
|   ├── inference.txt
|   ├── test.txt
│   └── spam.csv
├── demo/                    # App screenshots
│   ├── demo1.png
│   └── demo2.png
├── app.py                   # Streamlit web application
├── inference.py             # Batch inference script
├── requirements.txt         # Project dependencies
└── README.md                # This file
```