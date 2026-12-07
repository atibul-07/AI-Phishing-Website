import re
import joblib
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS


# IMPORTANT: keep this function with the SAME name as in your notebook,
# because the saved word_tfidf_vectorizer.pkl refers to it.
def tokenize_url(url):
    url = url.lower()
    return re.findall(r'[a-z0-9]+', url)


app = Flask(__name__)
CORS(app)

# Load the Word TF-IDF vectorizer and model once when the server starts
word_vectorizer = joblib.load("saved_models/word_tfidf_vectorizer.pkl")
word_model = joblib.load("saved_models/logistic_regression_word.pkl")

# Check loaded model and vectorizer
print("Model classes:", word_model.classes_)
print("Vectorizer vocabulary size:", len(word_vectorizer.vocabulary_))
print("Model feature count:", word_model.n_features_in_)

# Class 0 = Phishing, Class 1 = Legitimate
THRESHOLD = 0.5


def clean_url(url):
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    return url


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)

    if not data or "url" not in data or not str(data["url"]).strip():
        return jsonify({"error": "Please send JSON like {\"url\": \"https://example.com\"}"}), 400

    url = clean_url(str(data["url"]))

    features = word_vectorizer.transform([url])


    probabilities = word_model.predict_proba(features)[0]
    classes = list(word_model.classes_)

    phishing_index = classes.index(0)
    legitimate_index = classes.index(1)

    p_phish = float(probabilities[phishing_index])
    p_legitimate = float(probabilities[legitimate_index])
    
    is_phishing = p_phish >= THRESHOLD

    return jsonify({
        "url": url,
        "model_used": "Logistic Regression (Word TF-IDF)",
        "prediction": "Phishing Website" if is_phishing else "Legitimate Website",
        "phishing_probability": round(p_phish * 100, 2),
        "legitimate_probability": round(p_legitimate * 100, 2)
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)