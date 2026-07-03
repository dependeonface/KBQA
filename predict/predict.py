#!/usr/bin/env python3
"""ARI-KBQA prediction entry point."""

import argparse
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ari_kbqa.actor.predict_core import generate_res_meta_modify_KB
from ari_kbqa.actor.search_in_freebase import combine_dataset
from ari_kbqa.llamafactory.chat.chat_model import ChatModel
from ari_kbqa.similarity_check.retrieve import load_DPR_model
from ari_kbqa.utils.json_utils import load_json


def resolve_path(path_str: str) -> str:
    path = Path(path_str)
    if not path.is_absolute():
        path = ROOT / path
    return str(path)


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description="ARI-KBQA: generate logical forms")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config (e.g. configs/predict_cwq.yaml)",
    )
    args = parser.parse_args()

    config_path = resolve_path(args.config)
    config = load_config(config_path)

    test_data_path = resolve_path(config["data"]["test_data"])
    map_data_path = resolve_path(config["data"]["map_data"])
    output_path = resolve_path(config["output"]["path"])

    data = load_json(test_data_path)
    map_data = load_json(map_data_path)
    data = combine_dataset(data, map_data)

    dpr_path = resolve_path(config["models"]["dpr_encoder"])
    tokenizer, dpr_model = load_DPR_model(dpr_path)

    actor_args = {
        "model_name_or_path": resolve_path(config["models"]["actor"]["model_name_or_path"]),
        "template": config["models"]["actor"]["template"],
        "adapter_name_or_path": resolve_path(config["models"]["actor"]["adapter_name_or_path"]),
        "num_beams": config["models"]["actor"]["num_beams"],
    }
    reflect_args = {
        "model_name_or_path": resolve_path(config["models"]["reflect"]["model_name_or_path"]),
        "template": config["models"]["reflect"]["template"],
        "adapter_name_or_path": resolve_path(config["models"]["reflect"]["adapter_name_or_path"]),
        "num_beams": config["models"]["reflect"]["num_beams"],
    }

    actor_model = ChatModel(actor_args)
    reflect_model = ChatModel(reflect_args)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    time1 = time.time()
    generate_res_meta_modify_KB(
        data, actor_model, reflect_model, dpr_model, tokenizer, output_path
    )
    time2 = time.time()
    print(f"running time: {time2 - time1:.1f}s")
    print(f"output: {output_path}")


if __name__ == "__main__":
    main()
