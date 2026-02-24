import json

splits = {}

with open("dataset_bigvul.jsonl") as f:
    for line in f:
        s = json.loads(line)
        key = s["split"]
        splits[key] = splits.get(key, {"vul": 0, "clean": 0})
        splits[key]["vul" if s["label"] == 1 else "clean"] += 1

for k, v in splits.items():
    print(f"{k}: {v}")