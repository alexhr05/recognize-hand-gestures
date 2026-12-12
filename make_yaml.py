"""
Generate data.yaml (the Ultralytics dataset config) from class_map.json.
merge.py calls this automatically; run it by hand only if you edit class_map.json.
"""
import json
import os

import yaml

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def make_yaml():
    with open(os.path.join(BASE_DIR, "class_map.json")) as f:
        class_map = json.load(f)

    # JSON keys are strings ("0", "1", ...); order the names by numeric ID.
    names = [class_map[k] for k in sorted(class_map, key=int)]

    # Paths are relative to this folder; train.py passes the absolute path of
    # data.yaml, so Ultralytics resolves them correctly from any working dir.
    data = {
        "train": "merged/train/images",
        "val": "merged/valid/images",
        "nc": len(names),
        "names": names,
    }
    if os.path.isdir(os.path.join(BASE_DIR, "merged", "test", "images")):
        data["test"] = "merged/test/images"

    with open(os.path.join(BASE_DIR, "data.yaml"), "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)

    print("Generated data.yaml:")
    print(data)
    return data


if __name__ == "__main__":
    make_yaml()
