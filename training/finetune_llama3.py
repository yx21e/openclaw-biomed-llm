import argparse
import json
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Scaffold for Llama3 fine-tuning")
    parser.add_argument("--model_id", default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--train_jsonl", default="data/train.jsonl")
    args = parser.parse_args()

    train_path = Path(args.train_jsonl)
    if not train_path.exists():
        raise FileNotFoundError(
            f"Training file not found: {train_path}. Expected JSONL with prompt/completion fields."
        )

    records = load_jsonl(train_path)
    if not records:
        raise ValueError("No training records found.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(args.model_id)

    # This script intentionally stops after model/tokenizer load and dataset read.
    # Extend with PEFT/LoRA + Trainer when moving from scaffold to full training.
    print(f"Loaded model: {args.model_id}")
    print(f"Loaded training records: {len(records)}")
    print("Scaffold ready for fine-tuning extension.")


if __name__ == "__main__":
    main()

