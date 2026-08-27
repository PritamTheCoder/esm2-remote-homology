"""Single source of truth for family list, model settings, thresholds, and paths."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Family:
    name: str
    pfam_id: str
    function: str


FAMILIES: list[Family] = [
    Family("Globin", "PF00042", "Oxygen binding/transport"),
    Family("Trypsin (serine protease)", "PF00089", "Cleaves peptide bonds"),
    Family("Protein kinase domain", "PF00069", "Phosphorylates other proteins"),
    Family("Cytochrome c", "PF00034", "Electron transport"),
    Family("ATP synthase alpha/beta domain", "PF00006", "Makes ATP"),
    Family("Ribosomal protein L2", "PF00181", "Builds proteins (ribosome component)"),
]

# --- UniProt fetch ---
UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
MIN_LENGTH = 80
MAX_LENGTH = 450
MAX_PER_ORGANISM = 4
TARGET_PER_FAMILY = 50
UNIPROT_PAGE_SIZE = 500  # server-side page cap; larger pools are paged via the cursor Link header
MAX_HITS_PER_QUERY = 1000  # raw pool per family before organism-capping and bucket sampling

# --- Sequence identity (Biopython PairwiseAligner, local mode, BLOSUM62) ---
ALIGN_OPEN_GAP_SCORE = -10.0
ALIGN_EXTEND_GAP_SCORE = -0.5

# --- ESM-2 model ---
MODEL_NAME = "facebook/esm2_t33_650M_UR50D"
EMBED_BATCH_SIZE = 16

# --- Evaluation ---
PRECISION_K = 5
RECOVERY_K = 10
REMOTE_IDENTITY_THRESHOLD = 20.0  # percent identity below which a same-family pair is "remote"

RANDOM_SEED = 0

# --- Paths ---
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
PROTEINS_CSV = DATA_DIR / "proteins.csv"
IDENTITY_MATRIX_NPY = RESULTS_DIR / "identity_matrix.npy"
ESM_EMBEDDINGS_NPY = RESULTS_DIR / "esm_embeddings.npy"
ESM_SIMILARITY_MATRIX_NPY = RESULTS_DIR / "esm_similarity_matrix.npy"
METRICS_JSON = RESULTS_DIR / "metrics.json"
SCATTER_PNG = RESULTS_DIR / "scatter_identity_vs_esm.png"
HIGHLIGHTS_MD = RESULTS_DIR / "highlights.md"

# --- Supplementary figures ---
SCATTER_BY_FAMILY_PNG = RESULTS_DIR / "scatter_by_family.png"
PRECISION_BAR_PNG = RESULTS_DIR / "precision_at_5.png"
RANK_DUMBBELL_PNG = RESULTS_DIR / "remote_pair_ranks.png"
HARD_REGIME_PNG = RESULTS_DIR / "hard_regime_separation.png"

# --- Layer comparison ---
LAYER_COMPARISON_LAYERS = [8, 16, 24, 33]
LAYER_COMPARISON_JSON = RESULTS_DIR / "layer_comparison.json"
LAYER_COMPARISON_PNG = RESULTS_DIR / "layer_comparison.png"

# --- Sequence view figure ---
SEQUENCE_VIEW_PAIR_IDS = ("O80405", "P02210")  # Pisum sativum vs. Aplysia limacina globin
SEQUENCE_VIEW_PNG = RESULTS_DIR / "sequence_alignment_example.png"
