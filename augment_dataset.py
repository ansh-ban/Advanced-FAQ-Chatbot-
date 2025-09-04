import argparse, json, random
from itertools import product

TEMPLATES = [
    "Can you tell me: {q}?",
    "I would like to know {q}.",
    "Please help with this: {q}.",
    "What's the process for: {q}?",
    "How do I {core}?",
    "Guide me about {core}.",
    "Could you explain {core}?",
]

def core_from_question(q: str) -> str:
    q = q.strip().rstrip("?")
    if q.lower().startswith(("how do i", "how to")):
        return q.split(None, 3)[-1]
    return q

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out", dest="out_path", required=True)
    ap.add_argument("--multiplier", type=int, default=5, help="paraphrases per seed")
    args = ap.parse_args()

    with open(args.in_path, "r", encoding="utf-8") as f:
        base = json.load(f)

    out = []
    for item in base:
        q = item["question"]
        c = core_from_question(q)
        out.append(item)
        for _ in range(args.multiplier):
            t = random.choice(TEMPLATES)
            paraphrased = t.format(q=q, core=c)
            out.append({"question": paraphrased, "intent": item["intent"], "answer": item["answer"]})

    random.shuffle(out)
    with open(args.out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Augmented from {len(base)} to {len(out)} examples -> {args.out_path}")

if __name__ == "__main__":
    main()
