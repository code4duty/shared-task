# MedDRA Adverse Drug Event Normalization

This repository contains the source code for a retrieval-based entity normalization system designed to map informal patient-authored text (Adverse Drug Events) to standardized MedDRA terminology. It was developed in the context of the ALTA 2025 Shared Task.

## Repository Structure

*   `sapbert_model.py`: Implements dense retrieval using the pre-trained `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` transformer. Uses exact nearest-neighbor search via PyTorch matrix multiplication.
*   `retrieval_models.py`: Implements sparse lexical baselines including Fuzzy String Matching (baseline), BM25, Character TF-IDF, Word TF-IDF, and an Optimized Weighted TF-IDF Ensemble (3:1 character-to-word ratio).
*   `run_experiments.py`: Main orchestration script. Runs all models sequentially on the provided datasets and generates ranked prediction files.
*   `evaluate.py`: Evaluation script that calculates Accuracy@1, Accuracy@5, and Accuracy@10 against the gold standard labels.
*   `create_datasets.py`: Utility script for preprocessing and formatting the raw ALTA JSON data into trainable splits.

## Requirements

The project uses Python 3.8+ and standard data science libraries.
Install the requirements using:

```bash
pip install -r requirements.txt
```

## How to Run

1.  **Prepare Data:** Ensure the ALTA dataset files (`train.json`, `dev.json`, `test.json`, and the dictionary `meddra.json`) are placed in the `data/` directory.
2.  **Execute Models:** Run the main experiment script to generate predictions for all models:
    ```bash
    python run_experiments.py
    ```
3.  **Evaluate:** The evaluation script will automatically be called by `run_experiments.py` to output the Accuracy@K metrics.

## Methodology Highlights

This project demonstrates that while large-scale neural fine-tuning is often computationally prohibitive for large ontology matching (~75k MedDRA terms), a carefully weighted ensemble of Character and Word TF-IDF models can provide an extremely fast, scalable, and interpretable alternative.

For maximum accuracy on semantic mismatches (e.g., matching "tummy trouble" to "Abdominal pain"), the dense retrieval approach utilizing SapBERT embeddings proved superior, overcoming the "lexical overlap trap" that frequently causes sparse models like BM25 to fail.
