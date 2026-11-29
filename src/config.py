"""
Central configuration for the IMDb BiGRU sentiment project.

All paths are built relative to the project root so the code works the same
on Windows, macOS, Linux and Streamlit Community Cloud.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"                 # not committed to Git
DATASET_ARCHIVE = DATA_DIR / "raw" / "aclImdb_v1.tar.gz"   # official archive
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# End-to-end model: raw review string in -> sigmoid score out
MODEL_PATH = MODELS_DIR / "sentiment_bigru.keras"
# Best training checkpoint (integer sequences in -> score out)
CHECKPOINT_PATH = MODELS_DIR / "bigru_best_checkpoint.keras"
# Human-readable copy of the text-vectorization settings and vocabulary
VECTORIZER_CONFIG_PATH = MODELS_DIR / "vectorizer_config.json"
VOCABULARY_PATH = MODELS_DIR / "vocabulary.txt"
# Actual evaluation results written by the notebook and read by the app
METRICS_PATH = MODELS_DIR / "metrics.json"

DATASET_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"

# ---------------------------------------------------------------------------
# Reproducibility and data split
# ---------------------------------------------------------------------------
SEED = 42
VALIDATION_SIZE = 0.20      # 20% of the official training set -> validation

# ---------------------------------------------------------------------------
# Model hyperparameters - final values selected on the validation set
# (initial brief values were: embedding 128, dropout 0.3, plain truncation).
# The notebook defines and records the values actually used in metrics.json.
# ---------------------------------------------------------------------------
VOCAB_SIZE = 20_000
HEAD_TOKENS = 150
TAIL_TOKENS = 350
EMBEDDING_DIM = 64
GRU_UNITS = 64
SPATIAL_DROPOUT = 0.4
DROPOUT = 0.5
DENSE_UNITS = 64
BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 1e-3
DECISION_THRESHOLD = 0.5
# Scores closer than this to the decision threshold are shown as "low confidence"
# in the app (the label itself stays Positive / Negative).
LOW_CONFIDENCE_MARGIN = 0.15

# ---------------------------------------------------------------------------
# Original Traditional ML baseline (TF-IDF + LinearSVC).
# Copied from the original project's notebook/README; evaluated on the same
# official 25,000-review IMDb test set. Kept here unchanged for comparison.
# ---------------------------------------------------------------------------
BASELINE_NAME = "TF-IDF + Linear SVM"
BASELINE_METRICS = {
    "accuracy": 0.8889,
    "precision": 0.8920,
    "recall": 0.8849,
    "f1": 0.8884,
}
BASELINE_CONFUSION_MATRIX = [[11161, 1339], [1439, 11061]]
