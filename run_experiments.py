import subprocess
import os

models = ["bm25", "tfidf_char", "hybrid", "optimized", "weighted_tfidf"]
data_splits = [
    ("data/public_data/train.json", "Train"),
    ("data/processed/dev_split.json", "Development"),
    ("data/processed/mock_test_gold.json", "Testing (Local Mock)"),
]
dict_file = "data/public_data/meddra.json"

def run_cmd(cmd):
    print(f"Running: {cmd}")
    subprocess.run(cmd, shell=True, check=True)

def main():
    print("--- 1. Generating Datasets ---")
    run_cmd("python create_datasets.py")
    
    os.makedirs("results", exist_ok=True)
    
    # We will log everything to an artifact table later
    with open("results/final_report.txt", "w") as report:
        for ds_path, ds_name in data_splits:
            print(f"\n======== Running Phase: {ds_name} ========")
            report.write(f"\n======== Running Phase: {ds_name} ========\n")
            for model in models:
                out_path = f"results/{model}_{ds_name.split()[0].lower()}_preds.json"
                print(f"-> Testing {model}...")
                run_cmd(f"python retrieval_models.py {model} {ds_path} {dict_file} {out_path}")
                
                # Evaluate
                res = subprocess.run(f"python evaluate.py {ds_path} {out_path}", shell=True, capture_output=True, text=True)
                print(res.stdout)
                report.write(res.stdout)
        
        # Test SapBERT on the Mock Testing Data
        print(f"\n======== Running Phase: Testing (Local Mock) [SapBERT] ========")
        report.write(f"\n======== Running Phase: Testing (Local Mock) [SapBERT] ========\n")
        out_path = f"results/sapbert_testing_preds.json"
        run_cmd(f"python sapbert_model.py {data_splits[2][0]} {dict_file} {out_path}")
        res = subprocess.run(f"python evaluate.py {data_splits[2][0]} {out_path}", shell=True, capture_output=True, text=True)
        print(res.stdout)
        report.write(res.stdout)
        
        # Generate Final Output for CodaBench unlabelled test data
        print("\n======== GENERATING SUBMISSION FOR CODABENCH ========")
        test_no_label = "data/public_data/test_nolabels.json"
        submit_out = "answer.json"
        
        print("Using the strongest baseline (SapBERT) for final CodaBench submission...")
        run_cmd(f"python sapbert_model.py {test_no_label} {dict_file} {submit_out}")
        
    print("Done! Check results/final_report.txt for details.")

if __name__ == "__main__":
    main()
