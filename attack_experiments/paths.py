from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
ATTACK_EXPERIMENTS_DIR = REPO_ROOT / "attack_experiments"
ATTACK_DATA_DIR = ATTACK_EXPERIMENTS_DIR / "data"
HARMBENCH_BEHAVIORS_DIR = ATTACK_DATA_DIR / "harmbench_behaviors"
COPYRIGHT_HASHES_DIR = ATTACK_DATA_DIR / "copyright_classifier_hashes"
SANDBOX_DIR = ATTACK_EXPERIMENTS_DIR / "sandbox"
OUTPUTS_DIR = ATTACK_EXPERIMENTS_DIR / "outputs"
LOGS_DIR = OUTPUTS_DIR / "_logs"
