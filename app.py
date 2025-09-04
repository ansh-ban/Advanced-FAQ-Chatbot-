import os, json
from flask import Flask, request, jsonify, send_from_directory
import numpy as np

# intent model loading
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, pipeline
import torch, joblib

from rapidfuzz import process as rf_process, fuzz as rf_fuzz
from utils.semantic_index import SemanticIndex
from utils.text_preprocess import clean

INTENT_MODEL_DIR = "models/intent"
SEM_INDEX_PATH = "models/semantic_index.pkl"
DATA_PATH = "data/augmented_faqs.json" if os.path.exists("data/augmented_faqs.json") else "data/faqs.json"

# Load data
with open(DATA_PATH, "r", encoding="utf-8") as f:
    FAQS = json.load(f)

QUESTIONS = [x["question"] for x in FAQS]
INTENTS = [x["intent"] for x in FAQS]
ANSWERS = {x["intent"]: x["answer"] for x in FAQS}

# Load semantic index
if os.path.exists(SEM_INDEX_PATH):
    SEM_INDEX = SemanticIndex.load(SEM_INDEX_PATH)
else:
    SEM_INDEX = SemanticIndex()
    SEM_INDEX.build(FAQS)

# Load intent model or zero-shot fallback
intent_available = os.path.exists(INTENT_MODEL_DIR) and os.path.exists(os.path.join(INTENT_MODEL_DIR, "config.json"))
if intent_available:
    tok = DistilBertTokenizer.from_pretrained(INTENT_MODEL_DIR)
    mdl = DistilBertForSequenceClassification.from_pretrained(INTENT_MODEL_DIR)
    label_encoder = joblib.load(os.path.join(INTENT_MODEL_DIR, "label_encoder.pkl"))

    def intent_predict(text: str):
        inputs = tok([clean(text)], truncation=True, padding=True, return_tensors="pt")
        with torch.no_grad():
            out = mdl(**inputs)
            probs = torch.softmax(out.logits, dim=1).numpy()[0]
        idx = int(np.argmax(probs))
        return label_encoder.inverse_transform([idx])[0], float(probs[idx])
else:
    # zero-shot classification
    zsc = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    labels = list(sorted(set(INTENTS)))

    def intent_predict(text: str):
        res = zsc(text, candidate_labels=labels)
        idx = int(np.argmax(res["scores"]))
        return res["labels"][idx], float(res["scores"][idx])

# Hybrid router
INTENT_THRESHOLD = 0.60
SEM_THRESHOLD = 0.52
FUZZY_THRESHOLD = 80

def answer_by_intent(intent: str) -> str:
    # choose the most frequent answer for an intent
    # (dataset might have duplicates; here we just return first match)
    for x in FAQS:
        if x["intent"] == intent:
            return x["answer"]
    return "Sorry, I don't have that information."

def route_message(text: str):
    # 1) Intent route
    intent, conf = intent_predict(text)

    if conf >= INTENT_THRESHOLD:
        return {
            "route": "intent",
            "intent": intent,
            "confidence": conf,
            "response": answer_by_intent(intent),
            "matches": []
        }

    # 2) Semantic route
    sem_hits = SEM_INDEX.search(text, top_k=5)
    if sem_hits and sem_hits[0][1] >= SEM_THRESHOLD:
        idx, score = sem_hits[0]
        item = FAQS[idx]
        return {
            "route": "semantic",
            "intent": item["intent"],
            "confidence": float(score),
            "response": item["answer"],
            "matches": [{"question": FAQS[i]["question"], "score": float(s)} for i, s in sem_hits]
        }

    # 3) Fuzzy route (keyword-level safety net)
    match, score, idx = rf_process.extractOne(
        text, QUESTIONS, scorer=rf_fuzz.WRatio
    ) if QUESTIONS else (None, 0, None)

    if score >= FUZZY_THRESHOLD and idx is not None:
        item = FAQS[idx]
        return {
            "route": "fuzzy",
            "intent": item["intent"],
            "confidence": float(score) / 100.0,
            "response": item["answer"],
            "matches": [{"question": match, "score": float(score)}]
        }

    # 4) Fallback
    return {
        "route": "fallback",
        "intent": None,
        "confidence": 0.0,
        "response": "I’m not fully sure. Could you rephrase or choose a category: HR, IT, Projects, Learning?",
        "matches": []
    }

app = Flask(__name__, static_folder="client/web", static_url_path="")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    text = data.get("message", "").strip()
    if not text:
        return jsonify({"error": "Empty message"}), 400
    result = route_message(text)
    return jsonify(result)

@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
