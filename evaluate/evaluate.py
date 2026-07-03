#!/usr/bin/env python3
"""Step 3: Compute F1, Hit@1, and non-executable rate."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ari_kbqa.utils.json_utils import load_json, load_json_1_line


def FindstrInList(entry, elist):
    for item in elist:
        if entry in item:
            return True
    return False


def Find_P_R_F_HIT(fp, tp, fn):
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = (2 * precision * recall) / (precision + recall)
    hit = 1 if tp > 1e-40 else 0
    return [precision, recall, f1, hit]


def ans_acc(predict, gold):
    tp = 1e-40
    fp = 0.0
    fn = 0.0
    for x in gold:
        if FindstrInList(x, predict):
            tp += 1
        else:
            fn += 1
    for x in predict:
        x = x.strip()
        if not FindstrInList(x, gold):
            fp += 1
    precision, recall, f1, hit = Find_P_R_F_HIT(fp, tp, fn)
    return [precision, recall, f1, hit]


def evaluate_results_logical_form(data):
    p_mean = 0
    r_mean = 0
    f1_mean = 0
    hit1_mean = 0
    hit_list = []
    count_unavailable = 0
    for i in range(len(data)):
        if data[i]["golden_answer"] == []:
            count_unavailable += 1
            continue
        predict_data = data[i]["refined_answers"]
        golden_data = data[i]["golden_answer"]
        if None in golden_data:
            golden_data = ["None"]
        p, r, f1, hit1 = ans_acc(predict_data, golden_data)
        if int(hit1) == 0:
            hit_list.append(i)
        p_mean += p
        r_mean += r
        f1_mean += f1
        hit1_mean += hit1
    count = len(data)
    print("count unavailable:", count_unavailable)
    print("hit:", hit_list)
    print("hit num:", len(hit_list))
    print("available:", count - count_unavailable)
    print("p_mean:", p_mean, p_mean / count)
    print("r_mean:", r_mean / count)
    print("f1_mean:", f1_mean, f1_mean / count)
    print("hit1_mean:", hit1_mean, hit1_mean / count)


def calculate_non_ex(data):
    count = 0
    non_ex_list = []
    for i in range(len(data)):
        searched_answers = []
        for j in range(len(data[i]["searched_answers"])):
            searched_answers += data[i]["searched_answers"][j]
        if searched_answers == []:
            count += 1
            non_ex_list.append(i)
    print("non executable:", count)
    print("non executable list:", non_ex_list)
    print("rate:", count / len(data))


def load_results(path: str):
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
    parser = argparse.ArgumentParser(description="Evaluate KBQA results")
    parser.add_argument("--input", required=True, help="Evaluated results JSON file")
    args = parser.parse_args()

    input_path = resolve_path(args.input)
    result_data = load_results(input_path)

    calculate_non_ex(result_data)
    evaluate_results_logical_form(result_data)


if __name__ == "__main__":
    main()
