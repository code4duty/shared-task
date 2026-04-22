import json
import sys

def evaluate(gold_file, pred_file):
    with open(gold_file, "r") as f:
        golds = [json.loads(line) for line in f]
        
    with open(pred_file, "r") as f:
        preds = [json.loads(line) for line in f]
        
    # Build dictionary of predictions
    pred_dict = {p["id"]: p["preds"] for p in preds}
    
    total = 0
    correct_1 = 0
    correct_5 = 0
    correct_10 = 0
    
    for doc in golds:
        doc_id = doc["doc_id"]
        for i, mention in enumerate(doc["mentions"]):
            mention_id = f"{doc_id}-{i}"
            true_concepts = list(mention["concepts"].keys())
            
            if mention_id not in pred_dict:
                print(f"Warning: Missing prediction for {mention_id}")
                total += 1
                continue
                
            predicted_concepts = pred_dict[mention_id]
            
            # Check accuracy metrics
            top_1 = predicted_concepts[:1]
            top_5 = predicted_concepts[:5]
            top_10 = predicted_concepts[:10]
            
            # If ANY of the true concepts is within the top K, it counts as correct
            if any(tc in top_1 for tc in true_concepts): correct_1 += 1
            if any(tc in top_5 for tc in true_concepts): correct_5 += 1
            if any(tc in top_10 for tc in true_concepts): correct_10 += 1
            
            total += 1
            
    acc_1 = correct_1 / total if total > 0 else 0
    acc_5 = correct_5 / total if total > 0 else 0
    acc_10 = correct_10 / total if total > 0 else 0
    
    print(f"Results for {pred_file} against {gold_file}:")
    print(f"Total Samples: {total}")
    print(f"Acc@1:  {acc_1:.4f} (Correct: {correct_1}, Incorrect: {total - correct_1})")
    print(f"Acc@5:  {acc_5:.4f} (Correct: {correct_5}, Incorrect: {total - correct_5})")
    print(f"Acc@10: {acc_10:.4f} (Correct: {correct_10}, Incorrect: {total - correct_10})")
    print("-" * 40)
    
    return acc_1, acc_5, acc_10

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python evaluate.py <gold_json> <pred_json>")
        sys.exit(1)
    evaluate(sys.argv[1], sys.argv[2])
