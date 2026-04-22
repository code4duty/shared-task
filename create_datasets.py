import json
import random
import os

def create_datasets():
    print("Loading dev.json...")
    dev_path = "data/public_data/dev.json"
    with open(dev_path, "r") as f:
        dev_data = [json.loads(line) for line in f]
    
    # Shuffle predictably
    random.seed(42)
    random.shuffle(dev_data)
    
    split_idx = len(dev_data) // 2
    dev_split = dev_data[:split_idx]
    test_split = dev_data[split_idx:]
    
    os.makedirs("data/processed", exist_ok=True)
    
    with open("data/processed/dev_split.json", "w") as f:
        for item in dev_split:
            f.write(json.dumps(item) + "\n")
            
    with open("data/processed/mock_test_gold.json", "w") as f:
        for item in test_split:
            f.write(json.dumps(item) + "\n")
            
    with open("data/processed/mock_test_nolabel.json", "w") as f:
        for item in test_split:
            nolabel_item = {"doc_id": item["doc_id"], "text": item["text"], "mentions": []}
            for m in item["mentions"]:
                nolabel_item["mentions"].append({"text": m["text"], "offsets": m["offsets"]})
            f.write(json.dumps(nolabel_item) + "\n")
            
    print(f"Created dev_split.json with {len(dev_split)} samples.")
    print(f"Created mock_test_gold.json and mock_test_nolabel.json with {len(test_split)} samples.")

if __name__ == "__main__":
    create_datasets()
