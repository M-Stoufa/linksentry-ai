"""Create synthetic URL-only fixtures for smoke tests; not a performance benchmark."""

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/processed/synthetic.csv"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["URL", "label"])
        for index in range(60):
            writer.writerow([f"https://portal{index}.example.org/help", 1])
            writer.writerow([f"http://verify-account{index}.example.net/login?token={index}", 0])
    print(args.output)


if __name__ == "__main__":
    main()
