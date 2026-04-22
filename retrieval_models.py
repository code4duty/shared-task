import json
import logging
from rapidfuzz import process, fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
import numpy as np
from tqdm import tqdm
import fire

logging.basicConfig(level=logging.INFO)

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

def bm25_predict(mentions, corpus_names, corpus_ids, limit=30):
    logging.info("Building BM25 Index...")
    tokenized_corpus = [doc.split() for doc in corpus_names]
    bm25 = BM25Okapi(tokenized_corpus)
    all_preds = []
    
    for query in tqdm(mentions, desc="BM25"):
        tokenized_query = query.split()
        scores = bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:limit]
        preds = [corpus_ids[i] for i in top_indices]
        all_preds.append(preds)
        
    return all_preds

def tfidf_predict(mentions, corpus_names, corpus_ids, analyzer='char', ngram_range=(2,4), limit=30):
    logging.info(f"Building TF-IDF ({analyzer}) Index...")
    vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range)
    X_corpus = vectorizer.fit_transform(corpus_names)
    X_query = vectorizer.transform(mentions)
    
    all_preds = []
    logging.info("Calculating Cosine Similarities...")
    for i in tqdm(range(X_query.shape[0]), desc="TF-IDF"):
        sims = cosine_similarity(X_query[i], X_corpus).flatten()
        top_indices = np.argsort(sims)[::-1][:limit]
        preds = [corpus_ids[idx] for idx in top_indices]
        all_preds.append(preds)
        
    return all_preds

def ensemble_predict(mentions, corpus_names, corpus_ids, w1, w2, limit=30):
    logging.info("Building Ensemble TF-IDF Index...")
    v_char = TfidfVectorizer(analyzer='char', ngram_range=(2,4))
    v_word = TfidfVectorizer(analyzer='word', ngram_range=(1,2))
    
    Xc_corpus = v_char.fit_transform(corpus_names)
    Xw_corpus = v_word.fit_transform(corpus_names)
    
    Xc_query = v_char.transform(mentions)
    Xw_query = v_word.transform(mentions)
    
    all_preds = []
    logging.info("Calculating Ensemble Similarities...")
    for i in tqdm(range(Xc_query.shape[0]), desc="Ensemble"):
        sim_char = cosine_similarity(Xc_query[i], Xc_corpus).flatten()
        sim_word = cosine_similarity(Xw_query[i], Xw_corpus).flatten()
        sims = (w1 * sim_char) + (w2 * sim_word)
        top_indices = np.argsort(sims)[::-1][:limit]
        preds = [corpus_ids[idx] for idx in top_indices]
        all_preds.append(preds)
        
    return all_preds

def hybrid_predict(mentions, corpus_names, corpus_ids, limit=30):
    # Quick TF-IDF pre-filtering, then exact Rapidfuzz ratio ranking
    logging.info("Building Hybrid Pre-filter Index...")
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2,4))
    X_corpus = vectorizer.fit_transform(corpus_names)
    X_query = vectorizer.transform(mentions)
    
    all_preds = []
    for i in tqdm(range(X_query.shape[0]), desc="Hybrid"):
        query = mentions[i]
        # Pre-filter top 100 via TF-IDF
        sims = cosine_similarity(X_query[i], X_corpus).flatten()
        candidates_idx = np.argsort(sims)[::-1][:100]
        
        candidate_names = [corpus_names[idx] for idx in candidates_idx]
        
        # Exact string ranking via Rapidfuzz
        results = process.extract(query, candidate_names, scorer=fuzz.ratio, limit=limit)
        
        # results: (match_string, score, match_index_in_candidate_names)
        # map match_index_in_candidate_names -> candidates_idx -> corpus_ids
        preds = [corpus_ids[candidates_idx[res[2]]] for res in results]
        all_preds.append(preds)
        
    return all_preds

def run_model(model_name, test_file, dict_file, out_file):
    name_to_id = load_meddra(dict_file)
    corpus_names = list(name_to_id.keys())
    corpus_ids = list(name_to_id.values())
    
    with open(test_file, 'r') as f:
        docs = [json.loads(line) for line in f]
    
    all_mentions = []
    doc_mention_ids = []
    for doc in docs:
        for i, m in enumerate(doc["mentions"]):
            all_mentions.append(m["text"].strip().lower())
            doc_mention_ids.append(f"{doc['doc_id']}-{i}")
            
    if model_name == "bm25":
        preds_list = bm25_predict(all_mentions, corpus_names, corpus_ids)
    elif model_name == "tfidf_char":
        preds_list = tfidf_predict(all_mentions, corpus_names, corpus_ids, analyzer='char')
    elif model_name == "hybrid":
        preds_list = hybrid_predict(all_mentions, corpus_names, corpus_ids)
    elif model_name == "optimized":
        preds_list = ensemble_predict(all_mentions, corpus_names, corpus_ids, 0.5, 0.5)
    elif model_name == "weighted_tfidf":
        preds_list = ensemble_predict(all_mentions, corpus_names, corpus_ids, 0.75, 0.25)
    else:
        raise ValueError("Unknown model name.")
        
    output_data = []
    for i, preds in enumerate(preds_list):
        output_data.append({"id": doc_mention_ids[i], "preds": preds})
        
    with open(out_file, 'w') as f:
        for out in output_data:
            f.write(json.dumps(out) + "\n")
            
    print(f"[{model_name}] Wrote {len(output_data)} predictions to {out_file}")

if __name__ == '__main__':
    fire.Fire(run_model)
