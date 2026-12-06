from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
from scipy import sparse

def _l2_normalize_sparse_rows(X: sparse.csr_matrix) -> sparse.csr_matrix:
    """Row-wise L2 normalize a CSR matrix, safely handling zero rows."""
    if not sparse.isspmatrix_csr(X):
        X = X.tocsr()
    row_norms = np.sqrt(X.multiply(X).sum(axis=1)).A1
    # Avoid division by zero
    row_norms[row_norms == 0.0] = 1.0
    inv_norms = 1.0 / row_norms
    D = sparse.diags(inv_norms)
    return D @ X


def cosine_sim_sparse(X: sparse.csr_matrix) -> sparse.csr_matrix:
    """Return a square sparse cosine similarity matrix from a TF-IDF CSR matrix.

    Computes S = N * N^T where N is row-wise L2 normalized X.
    """
    N = _l2_normalize_sparse_rows(X)
    S = N @ N.T
    # Force explicit CSR for downstream ops
    return S.tocsr()


def top_k_similar_from_matrix(idx: int, sim_matrix: sparse.spmatrix, k: int = 10) -> List[Tuple[int, float]]:
    """Return top-K most similar indices and scores from a similarity matrix.

    Self index is excluded. Returns list of (index, score) sorted by score desc.
    """
    if sparse.issparse(sim_matrix):
        row = sim_matrix.getrow(idx)
        indices = row.indices
        scores = row.data
        # Exclude self
        mask = indices != idx
        indices = indices[mask]
        scores = scores[mask]
        # Sparse matrices do not store zero-similarity candidates. Add them back
        # so callers receive up to k distinct videos when the dataset is large
        # enough, even if only a subset shares vocabulary with the selected row.
        nonzero = {int(index) for index in indices}
        zero_indices = [
            candidate for candidate in range(sim_matrix.shape[0])
            if candidate != idx and candidate not in nonzero
        ]
        if zero_indices:
            indices = np.concatenate([indices, np.asarray(zero_indices, dtype=int)])
            scores = np.concatenate([scores, np.zeros(len(zero_indices))])
        if indices.size == 0:
            return []
        # Partial top-k using argpartition for efficiency
        k_eff = min(k, indices.size)
        part = np.argpartition(-scores, k_eff - 1)[:k_eff]
        top_idx = part[np.argsort(-scores[part])]
        return [(int(indices[i]), float(scores[i])) for i in top_idx]
    else:
        row = np.asarray(sim_matrix[idx], dtype=float)
        row[idx] = -np.inf  # exclude self
        k_eff = min(k, row.size - 1)
        part = np.argpartition(-row, k_eff)[:k_eff]
        top_idx = part[np.argsort(-row[part])]
        return [(int(i), float(row[i])) for i in top_idx]


def embed_with_sbert(texts: Sequence[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> np.ndarray:
    """Encode texts with SBERT and return a L2-normalized embedding matrix (n, d).

    Requires the 'sentence-transformers' package (already in requirements).
    """
    # Lazy import to keep import time light when SBERT isn't used
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    emb = model.encode(list(texts), convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=False)
    # L2 normalize
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    emb = emb / norms
    return emb


def cosine_sim_dense(embeddings: np.ndarray) -> np.ndarray:
    """Compute dense cosine similarity matrix from L2-normalized embeddings.

    If embeddings are not normalized, they will be normalized internally.
    """
    emb = np.asarray(embeddings, dtype=float)
    # Check approximate normalization; normalize if needed
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    if not np.allclose(norms, 1.0, atol=1e-3):
        norms[norms == 0.0] = 1.0
        emb = emb / norms
    return emb @ emb.T


__all__ = [
    "cosine_sim_sparse",
    "top_k_similar_from_matrix",
    "embed_with_sbert",
    "cosine_sim_dense",
]


