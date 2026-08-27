"""Computes pairwise sequence identity and ESM-2 embedding similarity for all proteins."""

import numpy as np
import pandas as pd
import torch
from Bio.Align import PairwiseAligner, substitution_matrices
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, EsmModel

import config


def load_proteins() -> pd.DataFrame:
    """Loads the cached protein table written by fetch_data.py."""
    return pd.read_csv(config.PROTEINS_CSV)


def percent_identity(aligner: PairwiseAligner, seq_a: str, seq_b: str) -> float:
    """Locally aligns two sequences and returns percent identity over the aligned region."""
    alignment = aligner.align(seq_a, seq_b)[0]
    counts = alignment.counts()
    aligned_length = counts.identities + counts.mismatches
    return 100.0 * counts.identities / aligned_length if aligned_length else 0.0


def compute_identity_matrix(sequences: list[str]) -> np.ndarray:
    """Computes pairwise percent identity for every unordered pair of sequences."""
    aligner = PairwiseAligner(
        mode="local",
        substitution_matrix=substitution_matrices.load("BLOSUM62"),
        open_gap_score=config.ALIGN_OPEN_GAP_SCORE,
        extend_gap_score=config.ALIGN_EXTEND_GAP_SCORE,
    )
    n = len(sequences)
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            matrix[i, j] = matrix[j, i] = percent_identity(aligner, sequences[i], sequences[j])
    return matrix


@torch.no_grad()
def embed_sequences(sequences: list[str]) -> np.ndarray:
    """Mean-pools ESM-2's per-residue hidden states (excluding BOS/EOS) for every sequence."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    model = EsmModel.from_pretrained(config.MODEL_NAME).to(device).eval()

    all_vecs = []
    for i in range(0, len(sequences), config.EMBED_BATCH_SIZE):
        batch = sequences[i : i + config.EMBED_BATCH_SIZE]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(device)
        hidden = model(**enc).last_hidden_state
        mask = enc["attention_mask"].clone()
        for row, length in enumerate(enc["attention_mask"].sum(1).tolist()):
            mask[row, 0] = 0
            mask[row, int(length) - 1] = 0
        mask = mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        all_vecs.append(pooled.cpu().numpy())
    return np.concatenate(all_vecs, axis=0)


def main() -> None:
    """Writes the identity matrix, ESM-2 embeddings, and ESM-2 similarity matrix, reusing caches."""
    config.RESULTS_DIR.mkdir(exist_ok=True)
    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)

    sequences = load_proteins()["sequence"].tolist()

    if config.IDENTITY_MATRIX_NPY.exists():
        print(f"{config.IDENTITY_MATRIX_NPY} already exists, skipping alignment")
    else:
        np.save(config.IDENTITY_MATRIX_NPY, compute_identity_matrix(sequences))
        print(f"wrote {config.IDENTITY_MATRIX_NPY}")

    if config.ESM_EMBEDDINGS_NPY.exists():
        print(f"{config.ESM_EMBEDDINGS_NPY} already exists, skipping embedding")
        embeddings = np.load(config.ESM_EMBEDDINGS_NPY)
    else:
        embeddings = embed_sequences(sequences)
        np.save(config.ESM_EMBEDDINGS_NPY, embeddings)
        print(f"wrote {config.ESM_EMBEDDINGS_NPY}")

    if config.ESM_SIMILARITY_MATRIX_NPY.exists():
        print(f"{config.ESM_SIMILARITY_MATRIX_NPY} already exists, skipping similarity")
    else:
        np.save(config.ESM_SIMILARITY_MATRIX_NPY, cosine_similarity(embeddings))
        print(f"wrote {config.ESM_SIMILARITY_MATRIX_NPY}")


if __name__ == "__main__":
    main()
