"""Project-wide constants. Every tunable number lives here so experiments stay reproducible.

Prices (Phase 6) will be added with their source URL and retrieval date.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MEASURED_DIR = DATA_DIR / "measured"  # MEASURED: timed on real hardware
SIMULATED_DIR = DATA_DIR / "simulated"  # SIMULATED: discrete-event simulation using measured service times
ARTIFACTS_DIR = ROOT / "artifacts"  # trained models, comparison tables
FIGURES_DIR = ROOT / "docs" / "figures"

SEED = 42

# --- Model under test (Phase 1) ---
MODEL_D_MODEL = 256
MODEL_N_HEADS = 4
MODEL_FF_DIM = 1024
MODEL_N_LAYERS = 4
MODEL_SEQ_LEN = 64
MODEL_N_CLASSES = 2
MODEL_VOCAB = 8192
TORCH_THREADS = 4

# --- Benchmark (Phase 1) ---
BENCH_BATCH_SIZES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
BENCH_WARMUP = 15
BENCH_PASSES = 150

# --- Host validity gates ---
# Windows: psutil.swap_memory().sout is always 0, so we gate on page-file growth and free RAM instead.
GATE_WINDOW_S = 10.0
GATE_MAX_SWAP_GROWTH_MB = 50.0
GATE_MIN_AVAILABLE_MB = 2048.0
LOAD_MAX_SWAP_GROWTH_MB = 100.0
LOAD_MAX_SEND_LAG_P99_MS = 20.0

# --- Serving (Phase 4) ---
MAX_QUEUE = 2048
DEFAULT_SLA_MS = 100.0
SLA_CHOICES_MS = (50.0, 100.0, 200.0)
