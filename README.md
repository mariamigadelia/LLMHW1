Code Plagiarism Detection System

Project Goal

The goal of this project is to detect code plagiarism using LLM-based and retrieval-based methods, and compare how well each method performs. I implemented four different techniques and evaluated them using a custom dataset with 32 labeled samples (both plagiarized and original).

The main objective was to understand:

How different detection methods work
heir trade-offs (speed, cost, accuracy)
When to use which method in real situations

---

Reference Data (My Chosen Sources)

I used two GitHub repositories as my reference corpus:

1) TheAlgorithms/Python

From this repo, I used:

 `graphs/`
`financial/`

2) Randomiser47/100-Python-Projects

From this repo, I used:

`Intermediate Projects/snake-game/`
`Intermediate Projects/Quiz Game/`
`Intermediate + Projects/selenium/`

I chose these because:

* They are realistic student-like projects
* They contain both algorithms and application code
* Code is short & self-contained → suitable for RAG
* Different styles → better plagiarism testing

---

Data Preparation

### Steps I followed:

1. Downloaded both repositories as ZIP files
2. Selected only the folders listed above
3. Removed all non-Python files
4. Cleaned code using regex:
 Normalized formatting

Chunking strategy:File-level

I used file-level chunking because:

Each file usually contains a single implementation
Fits in LLM context window
Simpler and more realistic for plagiarism detection
```

### Types of plagiarism I simulated:

✔ Variable renaming
✔ Removing comments
✔ Reordering code
✔ List comprehension instead of loops
✔ Same logic but different structure

Also, I added original code that should not be flagged.
Installation

```bash
git clone <repo-url>
cd APPLIED_AI_PROJECT

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Create `.env` with your API key:

```
OPENAI_API_KEY=your_key_here
```
Step 1 — Build Indexes

Run `01_indexing.ipynb`

Step 2

run `02_interactive.ipynb`


Step 3 — Full Evaluation

Run `03_evaluation.ipynb`
It generates:

* Metrics
* Charts
* Failure analysis
* Best parameters

---

🔬 Detection Methods (Explained Simply)

| Method       | How it Works               | Pros          | Cons                 |
| ------------ | -------------------------- | ------------- | -------------------- |
| Embedding    | Cosine similarity          | Fast          | Misses deep changes  |
| Direct LLM   | Sends code directly to LLM | Smart         | Slow + costly        |
| Standard RAG | LLM + retrieved files      | Balanced      | Depends on retrieval |
| Hybrid RAG   | Combines BM25 + Embedding  | Best Accuracy | Slightly slower      |

Best parameter from evaluation:

Hybrid RAG performs best when:
α = 0.6   # 60% embedding + 40% BM25


Final Recommendations

| Situation              | Best Method           |
| ---------------------- | --------------------- |
| Very fast screening    | Embedding-only        |
| Detailed investigation | Direct LLM            |
| Default usage          | Standard RAG          |
| High-stakes decision   | Hybrid RAG (BEST) |

Conclusion

This project helped me understand how search + LLM can work together.
The main lesson is:

Retrieval quality strongly affects LLM accuracy – so a good RAG pipeline is more effective and cheaper than using an LLM alone.

