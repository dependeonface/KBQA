#!/usr/bin/env python3
"""Step 1: Execute predicted logical forms on Freebase and collect answers."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ari_kbqa.actor.search_in_freebase import combine_dataset, search_all_in_freebase
from ari_kbqa.paths import CWQ_EXTRACTED, NAMEDICT, WQSP_EXTRACTED
from ari_kbqa.utils.json_utils import load_json, load_json_1_line, store_json


def preprocess_input_data(input_file_path: str):
    """Load JSONL (one JSON object per line) or regular JSON array."""
    data = []
    with open(input_file_path, "r", encoding="utf-8") as f:
        first_char = f.read(1)
    if first_char == "[":
        data = load_json(input_file_path)
    else:
        data = load_json_1_line(input_file_path)
    return data


def resolve_path(path_str: str) -> str:
    path = Path(path_str)
    if not path.is_absolute():
        path = ROOT / path
    return str(path)


def main():
    parser = argparse.ArgumentParser(description="Execute logical forms on Freebase")
    parser.add_argument("--dataset", choices=["cwq", "wqsp"], required=True)
    parser.add_argument("--input", required=True, help="Generated LF JSON/JSONL file")
    parser.add_argument("--output", required=True, help="Output searched results path")
    args = parser.parse_args()

    input_path = resolve_path(args.input)
    output_path = resolve_path(args.output)

    if args.dataset == "cwq":
        map_path = str(CWQ_EXTRACTED)
    else:
        map_path = str(WQSP_EXTRACTED)

    name_dict = load_json(str(NAMEDICT))
    map_data = load_json(map_path)

    data = preprocess_input_data(input_path)
    data = combine_dataset(data, map_data)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    if Path(output_path).exists():
        Path(output_path).unlink()

    search_all_in_freebase(data, name_dict, output_path)
    print(f"searched results written to: {output_path}")


if __name__ == "__main__":
    main()
