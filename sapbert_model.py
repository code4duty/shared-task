import json
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import fire

def load_meddra(filepath, lowercase=True):
    with open(filepath, 'r') as f:
        data = json.load(f)
    name_to_id = {}
    for c_id, names in data.items():
        for name in names:
            n = name.lower() if lowercase else name
            if n not in name_to_id:
                name_to_id[n] = c_id
    return name_to_id

def encode_in_batches(texts, tokenizer, model, device, batch_size=256):
    all_embs = []
    
    for i in tqdm(range(0, len(texts), batch_size), desc="Encoding"):
        batch = texts[i:i+batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True, return_tensors='pt', max_length=64).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            # Use CLS token embedding
            cls_emb = outputs.last_hidden_state[:, 0, :]
            # Normalize for cosine similarity
            cls_emb = torch.nn.functional.normalize(cls_emb, p=2, dim=1)
            all_embs.append(cls_emb.cpu())
            
    return torch.cat(all_embs, dim=0)

def run_sapbert(test_file, dict_file, out_file, limit=30):
    print("Loading MedDRA dictionary...")
    name_to_id = load_meddra(dict_file)
    corpus_names = list(name_to_id.keys())
    corpus_ids = list(name_to_id.values())
    
    print("Loading SapBERT model...")
    model_name = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    
    print("Encoding MedDRA Corpus (~74000 items)...")
    corpus_embeddings = encode_in_batches(corpus_names, tokenizer, model, device)
    
    # Move corpus embeddings to device for fast matmul if GPU is available
    # But for CPU, we'll keep it there.
    if torch.cuda.is_available():
        corpus_embeddings = corpus_embeddings.to(device)
        
    print("Loading test queries...")
    with open(test_file, 'r') as f:
        docs = [json.loads(line) for line in f]
    
    all_mentions = []
    doc_mention_ids = []
    for doc in docs:
        for i, m in enumerate(doc["mentions"]):
            all_mentions.append(m["text"].strip().lower())
            doc_mention_ids.append(f"{doc['doc_id']}-{i}")
            
    print("Encoding Queries...")
    query_embeddings = encode_in_batches(all_mentions, tokenizer, model, device)
    
    if torch.cuda.is_available():
        query_embeddings = query_embeddings.to(device)
        
    print("Calculating Similarities...")
    all_preds = []
    batch_size = 256
    
    # Calculate similarities in batches to save memory
    for i in tqdm(range(0, len(query_embeddings), batch_size), desc="Matching"):
        batch_queries = query_embeddings[i:i+batch_size]
        sims = torch.matmul(batch_queries, corpus_embeddings.T)
        
        # Get top-K indices
        topk_scores, topk_indices = torch.topk(sims, limit, dim=1)
        
        # CPU conversion
        topk_indices = topk_indices.cpu().numpy()
        
        for row in topk_indices:
            preds = [corpus_ids[idx] for idx in row]
            all_preds.append(preds)
            
    output_data = []
    for i, preds in enumerate(all_preds):
        output_data.append({"id": doc_mention_ids[i], "preds": preds})
        
    with open(out_file, 'w') as f:
        for out in output_data:
            f.write(json.dumps(out) + "\n")
            
    print(f"[SapBERT] Wrote {len(output_data)} predictions to {out_file}")

if __name__ == '__main__':
    fire.Fire(run_sapbert)
