"""Computes the three headline evaluation metrics comparing identity and ESM-2 similarity."""

import json

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

import config


def build_pairs_table(family: np.ndarray, identity_matrix: np.ndarray, cosine_matrix: np.ndarray) -> pd.DataFrame:
    """Builds a long-format table of every unordered protein pair with identity, cosine, and same_family."""
    i_idx, j_idx = np.triu_indices(len(family), k=1)
    return pd.DataFrame({
        "i": i_idx,
        "j": j_idx,
        "identity": identity_matrix[i_idx, j_idx],
        "esm_cosine": cosine_matrix[i_idx, j_idx],
        "same_family": family[i_idx] == family[j_idx],
    })


def precision_at_k(family: np.ndarray, score_matrix: np.ndarray, k: int) -> float:
    """Averages, over every protein, the fraction of its top-k neighbors sharing its family."""
    scores = score_matrix.copy()
    np.fill_diagonal(scores, -np.inf)
    top_k = np.argsort(-scores, axis=1)[:, :k]
    hits = family[top_k] == family[:, None]
    return float(hits.mean())


def recovery_rate(pairs: pd.DataFrame, score_matrix: np.ndarray, k: int) -> float:
    """Fraction of remote pairs (i, j) where j is among i's top-k neighbors under score_matrix."""
    remote = pairs[pairs.same_family & (pairs.identity < config.REMOTE_IDENTITY_THRESHOLD)]
    if remote.empty:
        return float("nan")
    scores = score_matrix.copy()
    np.fill_diagonal(scores, -np.inf)
    top_k = np.argsort(-scores, axis=1)[:, :k]
    recovered = [pair.j in top_k[pair.i] for pair in remote.itertuples()]
    return float(np.mean(recovered))


def separation_in_hard_regime(pairs: pd.DataFrame) -> dict:
    """Compares esm_cosine for same- vs different-family pairs restricted to identity% below threshold."""
    hard = pairs[pairs.identity < config.REMOTE_IDENTITY_THRESHOLD]
    same = hard[hard.same_family].esm_cosine
    diff = hard[~hard.same_family].esm_cosine
    _, p_value = mannwhitneyu(same, diff, alternative="two-sided")
    return {
        "n_same_family_pairs": int(len(same)),
        "n_different_family_pairs": int(len(diff)),
        "median_esm_cosine_same_family": float(same.median()),
        "median_esm_cosine_different_family": float(diff.median()),
        "mannwhitney_p_value": float(p_value),
    }


def main() -> None:
    """Computes and writes all three evaluation metrics to results/metrics.json."""
    family = pd.read_csv(config.PROTEINS_CSV)["family"].values
    identity_matrix = np.load(config.IDENTITY_MATRIX_NPY)
    cosine_matrix = np.load(config.ESM_SIMILARITY_MATRIX_NPY)
    pairs = build_pairs_table(family, identity_matrix, cosine_matrix)

    n_remote_pairs = int((pairs.same_family & (pairs.identity < config.REMOTE_IDENTITY_THRESHOLD)).sum())
    metrics = {
        "precision_at_5": {
            "identity": precision_at_k(family, identity_matrix, config.PRECISION_K),
            "esm_cosine": precision_at_k(family, cosine_matrix, config.PRECISION_K),
        },
        "remote_pair_recovery_at_10": {
            "n_remote_pairs": n_remote_pairs,
            "identity": recovery_rate(pairs, identity_matrix, config.RECOVERY_K),
            "esm_cosine": recovery_rate(pairs, cosine_matrix, config.RECOVERY_K),
        },
        "separation_in_hard_regime": separation_in_hard_regime(pairs),
    }

    config.RESULTS_DIR.mkdir(exist_ok=True)
    with open(config.METRICS_JSON, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"wrote {config.METRICS_JSON}")


if __name__ == "__main__":
    main()
