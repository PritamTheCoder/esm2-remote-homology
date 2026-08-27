"""Generates the headline scatter plot plus supplementary figures."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from evaluate import build_pairs_table

BLUE = "#2a78d6"  # the signal: same family / ESM-2
GRAY = "#9a9890"  # the context: different family / sequence identity
GRIDLINE = "#e1e0d9"
INK = "#0b0b0b"
MUTED_INK = "#52514e"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": GRIDLINE,
    "axes.labelcolor": MUTED_INK,
    "text.color": INK,
    "xtick.color": MUTED_INK,
    "ytick.color": MUTED_INK,
    "axes.grid": True,
    "grid.color": GRIDLINE,
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_pairs_with_labels() -> pd.DataFrame:
    """Builds the pairs table and attaches organism/accession/family labels for both proteins."""
    proteins = pd.read_csv(config.PROTEINS_CSV)
    identity_matrix = np.load(config.IDENTITY_MATRIX_NPY)
    cosine_matrix = np.load(config.ESM_SIMILARITY_MATRIX_NPY)
    pairs = build_pairs_table(proteins["family"].values, identity_matrix, cosine_matrix)
    for side in ("i", "j"):
        pairs[f"{side}_id"] = proteins["id"].values[pairs[side]]
        pairs[f"{side}_organism"] = proteins["organism"].values[pairs[side]]
        pairs[f"{side}_family"] = proteins["family"].values[pairs[side]]
    return pairs


def plot_scatter(pairs: pd.DataFrame) -> None:
    """Saves the identity-vs-ESM-cosine scatter plot, same family emphasized over different family."""
    fig, ax = plt.subplots(figsize=(7.5, 6))
    diff = pairs[~pairs.same_family]
    same = pairs[pairs.same_family]
    ax.scatter(diff.identity, diff.esm_cosine, s=12, alpha=0.35, color=GRAY, linewidths=0, label="different family")
    ax.scatter(same.identity, same.esm_cosine, s=12, alpha=0.6, color=BLUE, linewidths=0, label="same family")
    ax.axvline(config.REMOTE_IDENTITY_THRESHOLD, color=MUTED_INK, linewidth=0.8, linestyle="--", alpha=0.6)
    ax.text(config.REMOTE_IDENTITY_THRESHOLD + 1, ax.get_ylim()[0], "remote-pair\nthreshold", fontsize=8, color=MUTED_INK, va="bottom")
    ax.set_xlabel("Sequence identity (%)")
    ax.set_ylabel("ESM-2 cosine similarity")
    ax.set_title("ESM-2 similarity tracks function even where identity drops")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(config.SCATTER_PNG, dpi=150)
    plt.close(fig)


def plot_scatter_by_family(pairs: pd.DataFrame, families: list[str]) -> None:
    """Facets identity-vs-cosine by family, showing why only some families produce remote pairs."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True)
    for ax, family in zip(axes.flat, families):
        within = pairs[(pairs.i_family == family) & (pairs.j_family == family)]
        n_remote = int((within.identity < config.REMOTE_IDENTITY_THRESHOLD).sum())
        ax.scatter(within.identity, within.esm_cosine, s=10, alpha=0.5, color=BLUE, linewidths=0)
        ax.axvline(config.REMOTE_IDENTITY_THRESHOLD, color=MUTED_INK, linewidth=0.8, linestyle="--", alpha=0.6)
        ax.set_title(f"{family}\n{n_remote} remote pair{'s' if n_remote != 1 else ''}", fontsize=10)
    for ax in axes[-1, :]:
        ax.set_xlabel("Sequence identity (%)")
    for ax in axes[:, 0]:
        ax.set_ylabel("ESM-2 cosine similarity")
    fig.suptitle("Within-family identity vs. ESM-2 similarity, one panel per family", y=1.02)
    fig.tight_layout()
    fig.savefig(config.SCATTER_BY_FAMILY_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_precision_bar(precision_identity: float, precision_esm: float) -> None:
    """Saves a two-bar comparison of Precision@5 under identity ranking vs. ESM-2 ranking."""
    fig, ax = plt.subplots(figsize=(5, 5))
    methods = ["Sequence\nidentity", "ESM-2\ncosine"]
    values = [precision_identity, precision_esm]
    colors = [GRAY, BLUE]
    bars = ax.bar(methods, values, width=0.5, color=colors, edgecolor="none")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}", ha="center", color=INK, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel(f"Precision@{config.PRECISION_K}")
    ax.set_title(f"Precision@{config.PRECISION_K}: do top neighbors\nshare the true family?")
    ax.grid(axis="x")
    fig.tight_layout()
    fig.savefig(config.PRECISION_BAR_PNG, dpi=150)
    plt.close(fig)


def neighbor_ranks(score_matrix: np.ndarray) -> np.ndarray:
    """Returns, for each row, the 1-indexed rank of every column under descending score (self excluded)."""
    scores = score_matrix.copy()
    np.fill_diagonal(scores, -np.inf)
    order = np.argsort(-scores, axis=1)
    ranks = np.empty_like(order)
    row_idx = np.arange(order.shape[0])[:, None]
    ranks[row_idx, order] = np.arange(1, order.shape[1] + 1)
    return ranks


def plot_rank_dumbbell(pairs: pd.DataFrame, identity_matrix: np.ndarray, cosine_matrix: np.ndarray, n_proteins: int) -> None:
    """Shows, per remote pair, how far up the neighbor ranking ESM-2 moves the true partner vs. identity."""
    remote = pairs[pairs.same_family & (pairs.identity < config.REMOTE_IDENTITY_THRESHOLD)].copy()
    if remote.empty:
        return
    identity_ranks = neighbor_ranks(identity_matrix)
    esm_ranks = neighbor_ranks(cosine_matrix)
    remote["identity_rank"] = identity_ranks[remote.i, remote.j]
    remote["esm_rank"] = esm_ranks[remote.i, remote.j]
    remote = remote.sort_values("esm_rank", ascending=False).reset_index(drop=True)

    def short_name(organism: str) -> str:
        return organism.split(" (")[0]

    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(remote))))
    y = np.arange(len(remote))
    ax.hlines(y, remote.esm_rank, remote.identity_rank, color=GRIDLINE, linewidth=2, zorder=1)
    ax.scatter(remote.identity_rank, y, s=70, color=GRAY, zorder=2, label="rank under sequence identity")
    ax.scatter(remote.esm_rank, y, s=70, color=BLUE, zorder=3, label="rank under ESM-2 cosine")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{short_name(r.i_organism)} ↔ {short_name(r.j_organism)}" for r in remote.itertuples()], fontsize=8)
    ax.set_xlabel(f"Rank of true partner among {n_proteins - 1} candidates (lower = closer)")
    ax.set_title("ESM-2 moves each remote pair's partner far up the ranking\n(dashed line at rank 10 = the recovery@10 bar)")
    ax.axvline(config.RECOVERY_K, color=MUTED_INK, linewidth=0.8, linestyle="--", alpha=0.6)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=9)
    ax.grid(axis="y")
    fig.savefig(config.RANK_DUMBBELL_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_hard_regime_separation(pairs: pd.DataFrame, p_value: float) -> None:
    """Shows the esm_cosine distributions for same- vs different-family pairs within the hard identity regime."""
    hard = pairs[pairs.identity < config.REMOTE_IDENTITY_THRESHOLD]
    same = hard[hard.same_family].esm_cosine
    diff = hard[~hard.same_family].esm_cosine

    fig, ax = plt.subplots(figsize=(5.5, 6))
    box = ax.boxplot([diff, same], positions=[0, 1], widths=0.35, patch_artist=True, showfliers=False)
    for patch, color in zip(box["boxes"], [GRAY, BLUE]):
        patch.set_facecolor(color)
        patch.set_alpha(0.25)
        patch.set_edgecolor(color)
    for median, color in zip(box["medians"], [GRAY, BLUE]):
        median.set_color(color)
        median.set_linewidth(2)

    rng = np.random.default_rng(config.RANDOM_SEED)
    for x, values, color in [(0, diff, GRAY), (1, same, BLUE)]:
        jitter = rng.uniform(-0.12, 0.12, size=len(values))
        ax.scatter(np.full(len(values), x) + jitter, values, s=14, color=color, alpha=0.5, linewidths=0)

    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"different family\n(n={len(diff)})", f"same family\n(n={len(same)})"])
    ax.set_ylabel("ESM-2 cosine similarity")
    ax.set_title(f"Below {config.REMOTE_IDENTITY_THRESHOLD:.0f}% identity, ESM-2 still\nseparates function (p={p_value:.1e})")
    ax.grid(axis="x")
    fig.tight_layout()
    fig.savefig(config.HARD_REGIME_PNG, dpi=150)
    plt.close(fig)


def describe_pair(pair: pd.Series) -> str:
    """Formats one pair as a human-readable, named highlight line."""
    family_note = f"both {pair.i_family}" if pair.i_family == pair.j_family else f"{pair.i_family} vs. {pair.j_family}"
    return (
        f"{pair.i_organism} ({pair.i_id}) vs. {pair.j_organism} ({pair.j_id}) — {family_note}, "
        f"{pair.identity:.1f}% identity, {pair.esm_cosine:.2f} cosine similarity"
    )


def write_highlights(pairs: pd.DataFrame) -> None:
    """Writes the most extreme remote-pair recoveries and worst false positives to highlights.md."""
    remote = pairs[pairs.same_family & (pairs.identity < config.REMOTE_IDENTITY_THRESHOLD)]
    top_recoveries = remote.sort_values(["esm_cosine", "identity"], ascending=[False, True]).head(5)
    false_positives = pairs[~pairs.same_family].sort_values("esm_cosine", ascending=False).head(5)

    lines = ["# Highlights", "", "## Most extreme remote-pair recoveries", ""]
    lines += [f"- {describe_pair(p)}" for _, p in top_recoveries.iterrows()] or ["- none found"]
    lines += ["", "## Worst false positives (high ESM-2 similarity, different family)", ""]
    lines += [f"- {describe_pair(p)}" for _, p in false_positives.iterrows()]
    config.HIGHLIGHTS_MD.write_text("\n".join(lines) + "\n")


def main() -> None:
    """Writes the headline scatter plot, highlights.md, and the supplementary figures."""
    config.RESULTS_DIR.mkdir(exist_ok=True)
    proteins = pd.read_csv(config.PROTEINS_CSV)
    identity_matrix = np.load(config.IDENTITY_MATRIX_NPY)
    cosine_matrix = np.load(config.ESM_SIMILARITY_MATRIX_NPY)
    pairs = load_pairs_with_labels()
    metrics = json.loads(config.METRICS_JSON.read_text())

    plot_scatter(pairs)
    write_highlights(pairs)
    plot_scatter_by_family(pairs, [f.name for f in config.FAMILIES])
    plot_precision_bar(metrics["precision_at_5"]["identity"], metrics["precision_at_5"]["esm_cosine"])
    plot_rank_dumbbell(pairs, identity_matrix, cosine_matrix, len(proteins))
    plot_hard_regime_separation(pairs, metrics["separation_in_hard_regime"]["mannwhitney_p_value"])

    for path in (
        config.SCATTER_PNG, config.HIGHLIGHTS_MD, config.SCATTER_BY_FAMILY_PNG,
        config.PRECISION_BAR_PNG, config.RANK_DUMBBELL_PNG, config.HARD_REGIME_PNG,
    ):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
