import argparse, json
from utils.semantic_index import SemanticIndex

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="FAQ json")
    ap.add_argument("--out", required=True, help="Output .pkl path")
    args = ap.parse_args()

    with open(args.data, "r", encoding="utf-8") as f:
        items = json.load(f)

    idx = SemanticIndex()
    idx.build(items)
    idx.save(args.out)
    print(f"Saved semantic index to {args.out} for {len(items)} questions.")

if __name__ == "__main__":
    main()
