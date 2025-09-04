# Advanced FAQ Chatbot (Hybrid NLP + NLU)

Hybrid enterprise-ready FAQ bot with:
- **BERT intent classification** (fine-tune DistilBERT)
- **Semantic Search** (Sentence-Transformers embeddings)
- **Fuzzy Matching** (rapidfuzz)
- **Confidence routing** + graceful fallbacks
- **Flask API** + minimal web client

## Quickstart

```bash
# 1) Create env
python -m venv .venv && source .venv/bin/activate  # (Windows) .venv\Scripts\activate

# 2) Install deps
pip install -r requirements.txt

# 3) (Optional) Augment dataset with paraphrases
python scripts/augment_dataset.py --in data/faqs.json --out data/augmented_faqs.json

# 4) Train intent classifier (DistilBERT)
python train_intent.py --data data/augmented_faqs.json --out_dir models/intent

# 5) Build semantic index
python scripts/build_index.py --data data/augmented_faqs.json --out models/semantic_index.pkl

# 6) Run API
python app.py

# 7) Open the web client
# Visit http://127.0.0.1:5000 in your browser
```

## Endpoints
- `POST /chat` – JSON: `{ "message": "your question" }`
- Returns JSON: `{ "response": "...", "intent": "...", "confidence": 0.87, "route": "intent|semantic|fuzzy|fallback", "matches": [...] }`

## Notes
- If `models/intent` doesn't exist, the API falls back to **zero-shot classification** (`facebook/bart-large-mnli`) automatically.
- You can scale the dataset in `data/faqs.json` and re-run augmentation + training.
- This is production-friendly, but for enterprise deploys add auth, rate limits, logging to SIEM, and secrets management.
