"""Flask backend for CampusMate, a small college FAQ assistant."""

import json
import re
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


app = Flask(__name__)
FAQ_FILE = Path(__file__).with_name("faq_data.json")
FALLBACK_ANSWER = (
    "Sorry, I couldn't understand your question. Try asking something related "
    "to college services."
)
SIMILARITY_THRESHOLD = 0.20

# RegexpTokenizer works without downloading additional NLTK data files.
tokenizer = RegexpTokenizer(r"[a-zA-Z0-9]+")
stop_words = {
    "a", "an", "and", "are", "as", "at", "be", "can", "could", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "of", "on", "or",
    "please", "tell", "the", "there", "to", "what", "when", "where", "which",
    "who", "would", "you", "your",
}


def preprocess_text(text):
    """Lowercase, remove punctuation, tokenize, and remove common filler words."""
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
    return [word for word in tokenizer.tokenize(text) if word not in stop_words]


def load_faqs():
    """Read the FAQ collection from the project's JSON data file."""
    with FAQ_FILE.open(encoding="utf-8") as faq_file:
        faqs = json.load(faq_file)

    if not isinstance(faqs, list) or not faqs:
        raise ValueError("faq_data.json must contain a non-empty list of FAQs.")
    for faq in faqs:
        if not all(key in faq for key in ("question", "answer", "alternatives")):
            raise ValueError("Each FAQ needs a question, answer, and alternatives.")
    return faqs


faqs = load_faqs()

# Each FAQ can have several example phrasings. Vectorize them together so that
# the chatbot can match a student's wording to the same college service.
faq_phrasings = []
phrasing_faq_indexes = []
for faq_index, faq in enumerate(faqs):
    for phrasing in [faq["question"]] + faq["alternatives"]:
        faq_phrasings.append(phrasing)
        phrasing_faq_indexes.append(faq_index)

vectorizer = TfidfVectorizer(
    tokenizer=preprocess_text,
    token_pattern=None,
    lowercase=False,
    ngram_range=(1, 2),
)
faq_vectors = vectorizer.fit_transform(faq_phrasings)


def find_best_faq(question):
    """Return the most similar FAQ and its score, or None below the threshold."""
    question_vector = vectorizer.transform([question])
    scores = cosine_similarity(question_vector, faq_vectors).flatten()

    best_faq_index = None
    best_score = 0.0
    for phrasing_index, score in enumerate(scores):
        faq_index = phrasing_faq_indexes[phrasing_index]
        if score > best_score:
            best_faq_index = faq_index
            best_score = float(score)

    if best_faq_index is None or best_score < SIMILARITY_THRESHOLD:
        return None, best_score
    return faqs[best_faq_index], best_score


@app.get("/")
def home():
    return render_template("index.html", faq_count=len(faqs))


@app.post("/api/chat")
def chat():
    """Match a submitted question and return a real FAQ answer."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Please send your question as JSON."}), 400

    question = data.get("question", "")
    if not isinstance(question, str):
        return jsonify({"error": "Your question must be text."}), 400

    question = question.strip()
    if not question:
        return jsonify({"answer": "Please type a question about college services."})
    if len(question) > 500:
        return jsonify({"error": "Please keep your question under 500 characters."}), 400

    matched_faq, score = find_best_faq(question)
    if matched_faq is None:
        return jsonify({"answer": FALLBACK_ANSWER, "matched": False})

    return jsonify({
        "answer": matched_faq["answer"],
        "matched": True,
        "matched_question": matched_faq["question"],
        "similarity": round(score, 3),
    })


if __name__ == "__main__":
    app.run(debug=True)
