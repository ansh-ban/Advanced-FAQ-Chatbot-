import os, json, argparse
import numpy as np
from sklearn.preprocessing import LabelEncoder
from datasets import Dataset
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from utils.text_preprocess import clean

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to faqs.json or augmented_faqs.json")
    ap.add_argument("--out_dir", default="models/intent")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()

    with open(args.data, "r", encoding="utf-8") as f:
        items = json.load(f)

    texts = [clean(x["question"]) for x in items]
    labels_text = [x["intent"] for x in items]

    le = LabelEncoder()
    labels = le.fit_transform(labels_text)

    tok = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    enc = tok(texts, truncation=True, padding=True)

    ds = Dataset.from_dict({
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": labels
    })

    model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=len(le.classes_))

    os.makedirs(args.out_dir, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=args.out_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=5e-5,
        save_total_limit=1,
        logging_steps=50,
        save_steps=200,
    )

    trainer = Trainer(model=model, args=training_args, train_dataset=ds)
    trainer.train()

    # Save model + label encoder
    model.save_pretrained(args.out_dir)
    tok.save_pretrained(args.out_dir)
    import joblib; joblib.dump(le, os.path.join(args.out_dir, "label_encoder.pkl"))
    print(f"Saved intent model to {args.out_dir}")

if __name__ == "__main__":
    main()
