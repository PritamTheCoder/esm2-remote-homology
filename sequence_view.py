"""Renders the headline remote-pair alignment as two coiled, helix-style sequence ribbons.

Globins are ~75% alpha helix by real structure, so the coil is a fair visual
stand-in for the fold -- but it's a stylized cue, not a structural
prediction: no 3D coordinates are used, only the aligned sequence.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner, substitution_matrices
from matplotlib.patches import Circle

import config

AA_GROUPS = [
    ("AVLIMFWC", "#eb6834", "hydrophobic"),
    ("STNQY", "#1baf7a", "polar"),
    ("DE", "#e34948", "acidic"),
    ("KRH", "#2a78d6", "basic"),
    ("GP", "#4a3aa7", "special"),
]
AA_COLOR = {aa: color for group, color, _ in AA_GROUPS for aa in group}
RIBBON_COLOR = "#d9d6cc"
MATCH_COLOR = "#101c26"
GAP_RING = "#b5b2a8"

RESIDUES_PER_LINE = 38
DX = 0.24          # inches between residue positions along the coil
AMPLITUDE = 0.17    # inches, coil wave height
PERIOD = 7.2        # residues per full coil cycle (visual cue, not literal 3.6/turn)
BEAD_R = 0.078       # inches


def align_pair(seq_a: str, seq_b: str) -> tuple[str, str]:
    """Locally aligns two sequences with the pipeline's exact BLOSUM62 settings; returns gapped strings."""
    aligner = PairwiseAligner(
        mode="local",
        substitution_matrix=substitution_matrices.load("BLOSUM62"),
        open_gap_score=config.ALIGN_OPEN_GAP_SCORE,
        extend_gap_score=config.ALIGN_EXTEND_GAP_SCORE,
    )
    alignment = aligner.align(seq_a, seq_b)[0]
    return str(alignment[0]), str(alignment[1])


def coil_y(t: np.ndarray, baseline: float, phase: float) -> np.ndarray:
    """Returns the coil's vertical offset at position(s) t, for a smooth helix-style wave."""
    return baseline + AMPLITUDE * np.sin(2 * np.pi * t / PERIOD + phase)


def draw_ribbon(ax, x0: float, baseline: float, sequence: str, phase: float) -> None:
    """Draws one coiled ribbon with a colored bead per residue (a dim ring for gaps)."""
    n = len(sequence)
    t_smooth = np.linspace(0, n - 1, max(n * 12, 2))
    x_smooth = x0 + t_smooth * DX
    y_smooth = coil_y(t_smooth, baseline, phase)
    ax.plot(x_smooth, y_smooth, color=RIBBON_COLOR, linewidth=7, solid_capstyle="round", zorder=1)

    for k, letter in enumerate(sequence):
        x, y = x0 + k * DX, coil_y(np.array([k]), baseline, phase)[0]
        if letter == "-":
            ax.add_patch(Circle((x, y), BEAD_R * 0.6, facecolor="none", edgecolor=GAP_RING, linewidth=1, zorder=2))
            continue
        ax.add_patch(Circle((x, y), BEAD_R, facecolor=AA_COLOR.get(letter, RIBBON_COLOR), edgecolor="white", linewidth=0.7, zorder=3))
        ax.text(x, y, letter, ha="center", va="center", fontsize=5.6, color="white", family="monospace", zorder=4)


def draw_matches(ax, x0: float, y_top_base: float, y_bottom_base: float, phase_top: float, phase_bottom: float, top: str, bottom: str) -> None:
    """Draws a short connector between the two ribbons at every column where they agree exactly."""
    for k, (a, b) in enumerate(zip(top, bottom)):
        if a != b or a == "-":
            continue
        x = x0 + k * DX
        y1 = coil_y(np.array([k]), y_top_base, phase_top)[0] - BEAD_R
        y2 = coil_y(np.array([k]), y_bottom_base, phase_bottom)[0] + BEAD_R
        ax.plot([x, x], [y2, y1], color=MATCH_COLOR, linewidth=1.6, alpha=0.55, zorder=0)


def plot_alignment(seq_a: str, seq_b: str, label_a: str, label_b: str, identity: float, cosine: float, out_path) -> None:
    """Renders the two sequences as wrapped, coiled ribbons with connectors at matching residues."""
    lines = [
        (seq_a[i : i + RESIDUES_PER_LINE], seq_b[i : i + RESIDUES_PER_LINE])
        for i in range(0, len(seq_a), RESIDUES_PER_LINE)
    ]
    row_gap = AMPLITUDE * 2 + BEAD_R * 2 + 0.12
    block_gap = row_gap * 1.1
    block_h = 2 * row_gap + block_gap
    label_w = 2.15
    header_h = 0.85
    fig_w = label_w + RESIDUES_PER_LINE * DX + 0.35
    fig_h = header_h + len(lines) * block_h

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    for i, (top, bottom) in enumerate(lines):
        y_top = fig_h - header_h - i * block_h - row_gap / 2
        y_bottom = y_top - row_gap
        phase = i * 1.3  # varies the coil's phase per line so wrapped rows don't look identical
        draw_matches(ax, label_w, y_top, y_bottom, phase, phase, top, bottom)
        draw_ribbon(ax, label_w, y_top, top, phase)
        draw_ribbon(ax, label_w, y_bottom, bottom, phase)
        ax.text(label_w - 0.14, y_top, label_a, ha="right", va="center", fontsize=8)
        ax.text(label_w - 0.14, y_bottom, label_b, ha="right", va="center", fontsize=8)

    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(
        label_w, fig_h - 0.24,
        f"{identity:.1f}% raw sequence identity   ·   {cosine:.2f} ESM-2 cosine similarity",
        fontsize=12, ha="left", va="center", fontweight="bold",
    )

    legend_x = label_w
    legend_y = fig_h - 0.58
    for group, color, name in AA_GROUPS:
        ax.add_patch(Circle((legend_x, legend_y), BEAD_R * 0.85, facecolor=color, edgecolor="none"))
        ax.text(legend_x + BEAD_R + 0.06, legend_y, name, ha="left", va="center", fontsize=7.5, color="#52514e")
        legend_x += 0.09 * fig_w + 0.35

    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Aligns and renders the configured example pair to results/sequence_alignment_example.png."""
    df = pd.read_csv(config.PROTEINS_CSV)
    identity_matrix = np.load(config.IDENTITY_MATRIX_NPY)
    cosine_matrix = np.load(config.ESM_SIMILARITY_MATRIX_NPY)

    id_a, id_b = config.SEQUENCE_VIEW_PAIR_IDS
    row_a = df[df.id == id_a].iloc[0]
    row_b = df[df.id == id_b].iloc[0]
    i, j = row_a.name, row_b.name

    aligned_a, aligned_b = align_pair(row_a.sequence, row_b.sequence)
    label_a = f"{row_a.organism} ({row_a.id})"
    label_b = f"{row_b.organism} ({row_b.id})"

    config.RESULTS_DIR.mkdir(exist_ok=True)
    plot_alignment(aligned_a, aligned_b, label_a, label_b, identity_matrix[i, j], cosine_matrix[i, j], config.SEQUENCE_VIEW_PNG)
    print(f"wrote {config.SEQUENCE_VIEW_PNG}")


if __name__ == "__main__":
    main()
