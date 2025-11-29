# %%

import os
import pickle
import re
import numpy as np
from typing import Dict, Any

# sklearn is optional – check availability
try:
    from sklearn.metrics.pairwise import cosine_similarity
    _USE_SKLEARN = True
except ImportError:
    _USE_SKLEARN = False

# Globals (lazy-loaded)
_INDEX_DIR = "indexes"
_MODEL_CACHE = None
_EMB_CACHE = None
_TEXT_CACHE = None


# %%


def strip_noise(code_block: str) -> str:
    
    code_block = re.sub(r'(\'\'\'[\s\S]*?\'\'\'|"""[\s\S]*?""")', '', code_block)
    code_block = re.sub(r'#.*', '', code_block)
    code_block = re.sub(r'\s+', ' ', code_block).strip()
    return code_block
    


# %%


def load_index_data(folder: str = _INDEX_DIR,
                    model_name: str = "all-MiniLM-L6-v2"):
    """
    Loads embeddings & reference snippets.
    Initializes model only once.
    """

    global _MODEL_CACHE, _EMB_CACHE, _TEXT_CACHE

    emb_file = os.path.join(folder, "code_embeddings.npy")
    ref_file = os.path.join(folder, "processed_snippets.pkl")

    if not os.path.exists(emb_file):
        raise FileNotFoundError(f"Missing {emb_file}. Run indexing stage first.")
    if not os.path.exists(ref_file):
        raise FileNotFoundError(f"Missing {ref_file}. Re-index might be needed.")

    _EMB_CACHE = np.load(emb_file)

    with open(ref_file, "rb") as f:
        _TEXT_CACHE = pickle.load(f)

    if _EMB_CACHE.shape[0] != len(_TEXT_CACHE):
        raise ValueError("Embeddings / text count mismatch. Re-index required.")

    if _MODEL_CACHE is None:
        from sentence_transformers import SentenceTransformer
        _MODEL_CACHE = SentenceTransformer(model_name)

    print(f"Loaded {len(_TEXT_CACHE)} code entries.")
    return _EMB_CACHE, _TEXT_CACHE, _MODEL_CACHE



def vector_cosine(single_vec: np.ndarray, matrix_vecs: np.ndarray) -> np.ndarray:
    """
    Computes cosine similarity. Uses sklearn if available;
    otherwise falls back to numpy.
    """
    if _USE_SKLEARN:
        return cosine_similarity(single_vec, matrix_vecs)[0]

    # Manual cosine
    a_norm = np.linalg.norm(single_vec)
    B_norm = np.linalg.norm(matrix_vecs, axis=1)
    denom = np.where(a_norm * B_norm == 0, 1e-12, a_norm * B_norm)
    return (matrix_vecs @ single_vec[0]) / denom



def run_embedding_check(code: str,
                        top_k: int = 5,
                        threshold: float = 0.75,
                        model_name: str = "all-MiniLM-L6-v2",
                        folder: str = _INDEX_DIR) -> Dict[str, Any]:
    """
    Pure embedding retrieval approach.
    Returns: dict containing plagiarism status,
    similarity scores, & retrieved snippets.
    """
    global _MODEL_CACHE, _EMB_CACHE, _TEXT_CACHE

    if _EMB_CACHE is None or _TEXT_CACHE is None:
        load_index_data(folder, model_name)

    query_emb = _MODEL_CACHE.encode([code], convert_to_numpy=True)
    scores = vector_cosine(query_emb, _EMB_CACHE)

    top_ids = np.argsort(scores)[::-1][:top_k]
    matches = [
        {
            "index": int(i),
            "similarity": float(scores[i]),
            "snippet": _TEXT_CACHE[i][:1000] + ("...<truncated>" if len(_TEXT_CACHE[i]) > 1000 else "")
        }
        for i in top_ids
    ]

    max_sim = float(scores[top_ids[0]]) if len(top_ids) else 0.0
    plag_flag = max_sim >= threshold

    return {
        "is_plagiarized": plag_flag,
        "max_similarity": max_sim,
        "top_matches": matches
    }


# Example usage
sample = """import re def bhg(bhg: str) -> str: if len(re.findall("[ATCG]", bhg)) != len(bhg): 
raise ValueError("Invalid Str") return bhg.translate(bhg.maketrans("ATCG", "TAGC"))
if __name__ == "__main__": import doctest doctest.testmod()"""

result = run_embedding_check(sample, top_k=3, threshold=0.70)
result




# %%

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

with open("indexes/processed_snippets.pkl", "rb") as f:
    LOADED_TEXTS = pickle.load(f)

print(f"{len(LOADED_TEXTS)} reference files loaded for LLM-based review.")


# %%
def construct_llm_query(test_code: str, references: list) -> str:
    """
    Builds a prompt for direct LLM comparison.
    Includes test snippet + selection of references.
    """

    prompt = (
        "You are an expert at detecting code plagiarism.\n"
        "Assess the TEST CODE against multiple REFERENCE FILES.\n"
        "Consider structure, logic, renaming, or refactoring.\n\n"
        f"=== TEST CODE ===\n{test_code}\n\n"
        "=== REFERENCE FILES ===\n"
    )

    for n, code in enumerate(references, start=1):
        prompt += f"\n--- REF {n} ---\n"
        prompt += code[:1500] + "\n"  # control length

    prompt += (
        "\nIMPORTANT:\n"
        "1. Reply YES if plagiarism is detected.\n"
        "2. Otherwise reply NO.\n"
        "Provide a brief explanation.\n"
    )
    return prompt




# %%

def run_llm_check(code: str,
                  max_files: int = 5,
                  model: str = "gpt-3.5-turbo") -> Dict[str, Any]:

    code_clean = strip_noise(code)
    ref_subset = LOADED_TEXTS[:max_files]

    prompt = construct_llm_query(code_clean, ref_subset)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You evaluate code plagiarism."},
            {"role": "user", "content": prompt},
        ]
    )

    return {
        "model_used": model,
        "llm_response": response.choices[0].message.content
    }




# %%

def build_hybrid_prompt(code: str, docs: list) -> str:
    """
    Builds RAG-style prompt for retrieval + reasoning.
    """

    prompt = (
        "You are a plagiarism detection specialist.\n\n"
        "=== TEST CODE ===\n"
        f"{code}\n\n"
        "=== RETRIEVED FILES ===\n"
    )

    for i, doc in enumerate(docs, start=1):
        prompt += (
            f"\n--- FILE {i} (similarity: {doc['similarity']:.4f}) ---\n"
            f"{doc['snippet'][:2000]}\n"
        )

    prompt += (
        "\nFINAL QUESTION:\n"
        "Is the TEST CODE plagiarized? Reply YES/NO and give a short reason.\n"
    )
    return prompt




# %%

def detect_rag_method(code: str,
                      top_k: int = 5,
                      threshold: float = 0.75,
                      model: str = "gpt-4o-mini") -> Dict[str, Any]:

    emb_results = run_embedding_check(code, top_k=top_k, threshold=threshold)
    docs = emb_results["top_matches"]

    cleaned = strip_noise(code)
    prompt = build_hybrid_prompt(cleaned, docs)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You detect plagiarism using retrieval + reasoning."},
            {"role": "user", "content": prompt}
        ]
    )

    return {
        "retrieved_similarity": emb_results["max_similarity"],
        "retrieved_files": docs,
        "llm_response": response.choices[0].message.content
    }


# %%


# Hybrid BM25 + Embedding-based retrieval setup
from rank_bm25 import BM25Okapi

tokenized = [doc.split() for doc in LOADED_TEXTS]
bm25_engine = BM25Okapi(tokenized)
print("BM25 retrieval engine initialized.")



def bm25_retrieve(code: str, top_k: int = 5):
    tokens = code.split()
    scores = bm25_engine.get_scores(tokens)
    top_ids = np.argsort(scores)[::-1][:top_k]

    return [
        {
            "index": int(i),
            "score": float(scores[i]),
            "snippet": LOADED_TEXTS[i][:1000] + ("...<truncated>" if len(LOADED_TEXTS[i]) > 1000 else "")
        }
        for i in top_ids
    ]



def hybrid_retrieve(code: str,
                    top_k_emb: int = 5,
                    top_k_bm25: int = 5,
                    w_emb: float = 0.5,
                    w_bm25: float = 0.5):

    emb_out = run_embedding_check(code, top_k=top_k_emb)["top_matches"]
    emb_scores = {m["index"]: m["similarity"] for m in emb_out}

    bm25_out = bm25_retrieve(code, top_k=top_k_bm25)
    bm25_scores = {m["index"]: m["score"] for m in bm25_out}

    fused = []
    for idx in set(emb_scores.keys()) | set(bm25_scores.keys()):
        fused.append({
            "index": idx,
            "similarity": w_emb * emb_scores.get(idx, 0) + w_bm25 * bm25_scores.get(idx, 0),
            "from_embedding": emb_scores.get(idx, 0),
            "from_bm25": bm25_scores.get(idx, 0)
        })

    fused = sorted(fused, key=lambda x: x["similarity"], reverse=True)[:max(top_k_emb, top_k_bm25)]

    for item in fused:
        item["snippet"] = LOADED_TEXTS[item["index"]][:1000] + (
            "...<truncated>" if len(LOADED_TEXTS[item["index"]]) > 1000 else ""
        )

    return fused



def detect_hybrid_rag(code: str,
                      top_k_emb: int = 5,
                      top_k_bm25: int = 5,
                      w_emb: float = 0.5,
                      w_bm25: float = 0.5,
                      model: str = "gpt-4o-mini"):

    fused_docs = hybrid_retrieve(code, top_k_emb, top_k_bm25, w_emb, w_bm25)
    cleaned = strip_noise(code)
    prompt = build_hybrid_prompt(cleaned, fused_docs)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You judge plagiarism using hybrid retrieval."},
            {"role": "user", "content": prompt}
        ]
    )

    return {
        "retrieved_docs": fused_docs,
        "llm_response": response.choices[0].message.content
    }



