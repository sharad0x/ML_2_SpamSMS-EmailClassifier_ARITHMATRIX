import streamlit as st
import joblib
import re
import os
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# --- Pre-requisites ---

# Ensure NLTK data is available
@st.cache_resource
def download_nltk_data():
    """Downloads necessary NLTK data."""
    try:
        stopwords.words('english')
    except LookupError:
        st.info("Downloading NLTK resources (stopwords, punkt)...")
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        st.success("NLTK resources downloaded.")

download_nltk_data()

# Load the trained model and vectorizer
@st.cache_resource
def load_models():
    """Load the spam classifier model and TF-IDF vectorizer."""
    try:
        model = joblib.load('models/spam_classifier_model.pkl')
        vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
        return model, vectorizer
    except FileNotFoundError:
        st.error("Model files not found! Please run the 'Spam_Classifier.ipynb' notebook to train and save the models first.")
        return None, None

model, vectorizer = load_models()

# --- Prediction Logic ---

ps = PorterStemmer()

def preprocess_text(text):
    """Cleans, tokenizes, and stems the input text."""
    if not isinstance(text, str):
        return ""
    review = re.sub('[^a-zA-Z]', ' ', text)
    review = review.lower().split()
    review = [ps.stem(word) for word in review if word not in stopwords.words('english')]
    return ' '.join(review)

def predict(message):
    """Predicts if a message is Spam or Ham."""
    if not model or not vectorizer:
        return None, None
        
    processed_message = preprocess_text(message)
    if not processed_message:
        return "Ham", 0.0 # Default to Ham if message is empty after processing
        
    vectorized_message = vectorizer.transform([processed_message])
    prediction = model.predict(vectorized_message)[0]
    probability = model.predict_proba(vectorized_message)[0][1] # Probability of being spam

    label = "Spam" if prediction == 1 else "Ham"
    return label, probability

# --- Streamlit App UI ---

st.set_page_config(
    page_title="Spam Classifier",
    page_icon="📧",
    layout="centered"
)

st.title("Spam SMS / Email Classifier")
st.write(
    "Enter a message or upload a text file to check if it's spam or not. "
    "The model is a Naive Bayes classifier trained on a public SMS dataset."
)
st.markdown("---")

# Create tabs for different input methods
tab1, tab2 = st.tabs(["Type a Message", "Upload a .txt File"])

# Tab 1: Text Input
with tab1:
    st.header("Enter the message content below")
    message_input = st.text_area("Message:", height=200, placeholder="Type or paste your message here...")
    
    if st.button("Classify Message", key="classify_text"):
        if message_input:
            with st.spinner("Analyzing..."):
                label, probability = predict(message_input)
                
                if label == "Spam":
                    st.error(f"This looks like Spam! (Confidence: {probability*100:.2f}%)")
                else:
                    st.success(f"This looks like a legitimate message (Ham). (Spam Probability: {probability*100:.2f}%)")
        else:
            st.warning("Please enter a message to classify.")

# Tab 2: File Upload
with tab2:
    st.header("Upload a .txt file for classification")
    uploaded_file = st.file_uploader("Choose a .txt file", type="txt")
    
    if uploaded_file is not None:
        # To read file as string:
        try:
            file_content = uploaded_file.getvalue().decode("utf-8")
            st.text_area("File Content:", file_content, height=250)
            
            if st.button("Classify File Content", key="classify_file"):
                with st.spinner("Analyzing..."):
                    label, probability = predict(file_content)
                    
                    if label == "Spam":
                        st.error(f"The content of the file looks like Spam! (Confidence: {probability*100:.2f}%)")
                    else:
                        st.success(f"The content of the file looks legitimate (Ham). (Spam Probability: {probability*100:.2f}%)")

        except Exception as e:
            st.error(f"Error reading or processing file: {e}")

# Sidebar for additional information
with st.sidebar:
    st.header("About")
    st.info(
        "This application uses a Multinomial Naive Bayes model to classify messages. "
        "The model was trained on the SMS Spam Collection Dataset from Kaggle."
    )
    st.header("Model Performance")
    st.markdown("""
    - **Accuracy**: ~97.0%
    - **Precision**: ~99.1%
    - **Recall**: ~77.9%
    """)
    st.markdown("[View on GitHub](https://github.com/your-username/Spam-Classifier)") # Replace with your repo link