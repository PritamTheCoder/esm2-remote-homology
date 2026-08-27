"""Repeats Precision@5 and recovery@10 at four ESM-2 layers to check the result isn't layer-specific."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, EsmModel

import config
from evaluate import build_pairs_table, precision_at_k, recovery_rate
from make_figures import INK  # importing also applies its shared matplotlib rcParams

BLUE = "#2a78d6"
ORANGE = "#eb6834"


@torch.no_grad()
def embed_layers(sequences: list[str], layers: list[int]) -> dict[int, np.ndarray]:
    """Mean-pools ESM-2 hidden states (excluding BOS/EOS) at each requested layer, in one forward pass."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    model = EsmModel.from_pretrained(config.MODEL_NAME).to(device).eval()

    layer_vecs = {layer: [] for layer in layers}
    for i in range(0, len(sequences), config.EMBED_BATCH_SIZE):
        batch = sequences[i : i + config.EMBED_BATCH_SIZE]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(device)
        hidden_states = model(**enc, output_hidden_states=True).hidden_states
        mask = enc["attention_mask"].clone()
        for row, length in enumerate(enc["attention_mask"].sum(1).tolist()):
            mask[row, 0] = 0
            mask[row, int(length) - 1] = 0
        mask = mask.unsqueeze(-1)
        for layer in layers:
            pooled = (hidden_states[layer] * mask).sum(1) / mask.sum(1)
            layer_vecs[layer].append(pooled.cpu().numpy())
    return {layer: np.concatenate(vecs, axis=0) for layer, vecs in layer_vecs.items()}


def plot_layer_comparison(results: dict[int, dict[str, float]]) -> None:
    """Saves a grouped bar chart of Precision@5 and recovery@10 across the compared layers."""
    layers = sorted(results)
    precision = [results[layer]["precision_at_5"] for layer in layers]
    recovery = [results[layer]["recovery_at_10"] for layer in layers]

    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(layers))
    width = 0.35
    bars_p = ax.bar(x - width / 2, precision, width, color=BLUE, label=f"Precision@{config.PRECISION_K}")
    bars_r = ax.bar(x + width / 2, recovery, width, color=ORANGE, label=f"Recovery@{config.RECOVERY_K}")
    for bars in (bars_p, bars_r):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height + 0.02, f"{height:.2f}", ha="center", fontsize=9, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels([f"layer {layer}" for layer in layers])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Does the result hold at every ESM-2 layer?")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    fig.savefig(config.LAYER_COMPARISON_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Writes results/layer_comparison.json and .png comparing layers 8, 16, 24, and 33 (final)."""
    proteins = pd.read_csv(config.PROTEINS_CSV)
    sequences = proteins["sequence"].tolist()
    family = proteins["family"].values
    identity_matrix = np.load(config.IDENTITY_MATRIX_NPY)
    pairs = build_pairs_table(family, identity_matrix, identity_matrix)  # esm_cosine column unused below

    torch.manual_seed(config.RANDOM_SEED)
    embeddings_by_layer = embed_layers(sequences, config.LAYER_COMPARISON_LAYERS)

    results = {}
    for layer, embeddings in embeddings_by_layer.items():
        cosine_matrix = cosine_similarity(embeddings)
        results[layer] = {
            "precision_at_5": precision_at_k(family, cosine_matrix, config.PRECISION_K),
            "recovery_at_10": recovery_rate(pairs, cosine_matrix, config.RECOVERY_K),
        }

    config.RESULTS_DIR.mkdir(exist_ok=True)
    config.LAYER_COMPARISON_JSON.write_text(json.dumps(results, indent=2))
    plot_layer_comparison(results)
    print(f"wrote {config.LAYER_COMPARISON_JSON}")
    print(f"wrote {config.LAYER_COMPARISON_PNG}")


if __name__ == "__main__":
    main()
