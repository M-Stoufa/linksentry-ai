"""Training, evaluation, and local inference commands."""

import argparse
import json
from pathlib import Path

from phishing_url_detector.artifact import load_any_model
from phishing_url_detector.training import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Lexical phishing URL detector")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--dataset", type=Path, required=True)
    training.add_argument("--model", type=Path, default=Path("models/model.json"))
    training.add_argument("--config", type=Path, default=Path("configs/training.json"))
    training.add_argument("--version", default="1.0.0")
    inference = commands.add_parser("predict")
    inference.add_argument("--model", type=Path, default=Path("models/model.json"))
    inference.add_argument("url")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument(
        "--metadata", type=Path, default=Path("models/model.json.metadata.json")
    )
    args = parser.parse_args()
    if args.command == "train":
        result = train(args.dataset, args.model, args.config, args.version)
    elif args.command == "predict":
        result = load_any_model(args.model).predict(args.url)
    else:
        result = json.loads(args.metadata.read_text(encoding="utf-8"))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
