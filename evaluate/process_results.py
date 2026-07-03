#!/usr/bin/env python3
"""Step 2: Append golden answers and refine searched answers."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ari_kbqa.paths import CWQ_EXTRACTED, WQSP_EXTRACTED
from ari_kbqa.utils.json_utils import load_json, load_json_1_line, store_json


def append_golden_CWQ(predict_data, golden_data):
    for i in range(len(predict_data)):
        gold_index = int(predict_data[i]["index"])
        predict_data[i]["golden_answer"] = golden_data[gold_index]["answer_name"]
    return predict_data


def append_golden_WQSP(predict_data, golden_data):
    for i in range(len(predict_data)):
        golden_index = int(predict_data[i]["index"])
        golden_answers = []
        for j in range(len(golden_data[golden_index]["answer_name"])):
            golden_answers += golden_data[golden_index]["answer_name"][j]
        golden_answers = list(set(golden_answers))
        if golden_answers == [None]:
            golden_answers = []
            for j in range(len(golden_data[golden_index]["answer_id"])):
                golden_answers += golden_data[golden_index]["answer_id"][j]
        golden_answers = list(set(golden_answers))
        new_golden_answers = []
        for ans in golden_answers:
            if ans != "" and ans is not None:
                new_golden_answers.append(ans.strip())
        predict_data[i]["golden_answer"] = new_golden_answers
    return predict_data


def find_all_subsets(lists):
    sets = [set(lst) for lst in lists]
    subsets = []
    large_sets = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            if sets[i].issubset(sets[j]):
                if sets[i] != set() and sets[i] != sets[j]:
                    subsets.append(i)
                    large_sets.append(j)
            elif sets[j].issubset(sets[i]):
                if sets[j] != set() and sets[i] != sets[j]:
                    subsets.append(j)
                    large_sets.append(i)
    return subsets, large_sets


def refine_answers(data):
    for i in range(len(data)):
        subsets, large_sets = find_all_subsets(data[i]["searched_answers"])
        refined_answers = []
        for j in range(len(data[i]["searched_answers"])):
            refined_answers += data[i]["searched_answers"][j]
        data[i]["refined_answers"] = list(set(refined_answers))
    for i in range(len(data)):
        filtered_answers = []
        for j in range(len(data[i]["refined_answers"])):
            if "m." not in data[i]["refined_answers"][j] and "g." not in data[i]["refined_answers"][j]:
                filtered_answers.append(data[i]["refined_answers"][j])
        data[i]["refined_answers"] = filtered_answers
    return data


def load_results(path: str):
    path_obj = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        first_char = f.read(1)
    if first_char == "[":
        return load_json(path)
    return load_json_1_line(path)


def resolve_path(path_str: str) -> str:
    path = Path(path_str)
    if not path.is_absolute():
        path = ROOT / path
    return str(path)


def main():
    parser = argparse.ArgumentParser(description="Append golden answers and refine predictions")
    parser.add_argument("--dataset", choices=["cwq", "wqsp"], required=True)
    parser.add_argument("--input", required=True, help="Searched results JSON/JSONL file")
    parser.add_argument("--output", required=True, help="Evaluated results output path")
    args = parser.parse_args()

    input_path = resolve_path(args.input)
    output_path = resolve_path(args.output)

    predict_data = load_results(input_path)

    if args.dataset == "cwq":
        golden_data = load_json(str(CWQ_EXTRACTED))
        predict_data = append_golden_CWQ(predict_data, golden_data)
    else:
        golden_data = load_json(str(WQSP_EXTRACTED))
        predict_data = append_golden_WQSP(predict_data, golden_data)

    refine_answers(predict_data)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    store_json(predict_data, output_path)
    print(f"evaluated results written to: {output_path}")


if __name__ == "__main__":
    main()
