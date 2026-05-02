# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

Python 3.14.2 with `.venv` virtual environment (created via uv).

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install requests pandas scikit-learn jupyter transformers tqdm torch
```

Start Jupyter:

```bash
jupyter notebook
# or
jupyter lab
```

## Project Structure

Single-file workshop: `notebook.ipynb`. No modules, no tests, no build step.

`embeddings.bin` — pickle file storing precomputed BERT embeddings dict `{field: np.ndarray}`.

## Architecture

Data flows through three progressively richer search approaches, all in the notebook:

**1. Data loading**
Fetches `documents.json` from GitHub → flattened list of dicts with keys `course`, `section`, `question`, `text`. Loaded into a pandas DataFrame.

**2. TF-IDF text search (`TextSearch` class)**
- Fits one `TfidfVectorizer` per field (`section`, `question`, `text`)
- `search()` computes cosine similarity per field, sums scores with optional per-field `boost` multipliers, applies boolean course `filters` via array masking
- Returns top-N records as `list[dict]`

**3. Vector search (SVD / NMF)**
- Applies `TruncatedSVD` or `NMF` (n_components=16) to the TF-IDF matrix of the `text` field
- Query is transformed through the same vectorizer → dimensionality reducer pipeline
- Cosine similarity in the reduced embedding space

**4. BERT embeddings**
- Model: `bert-base-uncased` via HuggingFace `transformers`
- Sentence embedding: mean pool over `last_hidden_state` (shape: `[batch, seq_len, 768]` → `[batch, 768]`)
- Computed in batches of 8 via `compute_embeddings()` / `make_batches()`
- Saved/loaded via `pickle` to `embeddings.bin`
- GPU note: move tensors to CPU before `.numpy()` with `.cpu()`
