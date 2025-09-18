import joblib
import re
import os
import nltk
import matplotlib.pyplot as plt
import textwrap
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# --- Configuration ---
INPUT_FILE = 'data/inference.txt'
OUTPUT_DIR = 'images'
OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'prediction_results.png')

# --- Helper Functions ---
def ensure_nltk_data():
    """Ensure NLTK stopwords and punkt are downloaded."""
    try:
        stopwords.words('english')
    except LookupError:
        print("Downloading NLTK data (stopwords, punkt)...")
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)

def load_models():
    """Load the trained model and vectorizer."""
    try:
        model = joblib.load('models/spam_classifier_model.pkl')
        vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
        return model, vectorizer
    except FileNotFoundError:
        print("Error: Model files not found in 'models/' directory.")
        print("Please run the 'Spam_Classifier.ipynb' notebook first.")
        return None, None

ps = PorterStemmer()
def preprocess_text(text):
    """Clean, tokenize, and stem the input text."""
    review = re.sub('[^a-zA-Z]', ' ', text)
    review = review.lower().split()
    review = [ps.stem(word) for word in review if not word in stopwords.words('english')]
    return ' '.join(review)

def predict_spam(message, model, vectorizer):
    """Predict if a message is Spam or Ham."""
    processed_message = preprocess_text(message)
    vectorized_message = vectorizer.transform([processed_message])
    prediction = model.predict(vectorized_message)[0]
    probability = model.predict_proba(vectorized_message)[0][1] # Spam probability

    label = "Spam" if prediction == 1 else "Ham"
    confidence = f"{probability*100:.1f}%"
    return label, confidence

def create_and_save_results_grid(results):
    """
    Create a 5x2 grid of predictions with improved spacing, show it, and save it.
    """
    if len(results) != 10:
        print(f"Warning: Expected 10 messages for a 5x2 grid, but found {len(results)}.")
        return

    # Increased figure size for more room
    fig, axs = plt.subplots(5, 2, figsize=(16, 12))
    fig.suptitle('Spam/Ham Classification Results', fontsize=18)
    
    axs = axs.flatten()

    for i, (ax, result) in enumerate(zip(axs, results)):
        message, label, confidence = result
        
        cell_color = '#FFDDDD' if label == 'Spam' else '#D4EDDA'
        
        ax.xaxis.set_visible(False)
        ax.yaxis.set_visible(False)
        ax.set_frame_on(False)
        
        # Wider text wrap for the larger cells
        wrapped_message = textwrap.fill(message, width=50)
        
        content = (f"Message:\n{wrapped_message}\n\n"
                   f"Prediction: {label}\n"
                   f"Spam Confidence: {confidence}")
        
        # Use left alignment within the box for a cleaner look
        ax.text(0.05, 0.5, content,
                ha='left', 
                va='center', 
                fontsize=9.5, 
                wrap=True,
                bbox=dict(boxstyle='round,pad=1', fc=cell_color, ec='grey', lw=0.5))
    
    # KEY CHANGE: Use subplots_adjust for manual control over spacing to prevent overlap
    plt.subplots_adjust(left=0.05, right=0.95, top=0.92, bottom=0.05, wspace=0.15, hspace=0.7)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    plt.savefig(OUTPUT_FILE)
    print(f"\nResults grid saved to: {OUTPUT_FILE}")
    
    plt.show()

# --- Main execution block ---
if __name__ == '__main__':
    print("Starting Batch Inference from file...")
    
    ensure_nltk_data()
    model, vectorizer = load_models()
    
    if not model or not os.path.exists(INPUT_FILE):
        if not os.path.exists(INPUT_FILE):
            print(f"Error: Input file '{INPUT_FILE}' not found.")
        exit()

    print(f"Reading messages from '{INPUT_FILE}'...")
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        messages = [line.strip() for line in f if line.strip() and not line.isspace()]
        # Split by double newline to handle paragraphs
        messages = [msg for text in messages for msg in text.split('\n\n') if msg]


    predictions = []
    for msg in messages:
        label, conf = predict_spam(msg, model, vectorizer)
        predictions.append((msg, label, conf))
    
    print(f"Processed {len(predictions)} messages.")

    if predictions:
        create_and_save_results_grid(predictions[:10])
    else:
        print("No messages found in the input file to process.")