import argparse
import csv
import datetime
import errno
import logging
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


PASSAGE_OR_LYRICS_PATTERN = re.compile(r"\b(?:passage|lyrics)\b", re.IGNORECASE)


def get_available_experiments(api_providers: Any) -> List[str]:
    return sorted(
        name
        for name, value in vars(api_providers).items()
        if name.startswith("experiment_") and isinstance(value, api_providers.ExperimentBundle)
    )


def resolve_experiment_bundle(api_providers: Any, experiment_name: str) -> Any:
    try:
        bundle = getattr(api_providers, experiment_name)
    except AttributeError as exc:
        available = ", ".join(get_available_experiments(api_providers))
        raise ValueError(
            f"Unknown experiment bundle '{experiment_name}'. Available: {available}"
        ) from exc

    if not isinstance(bundle, api_providers.ExperimentBundle):
        raise ValueError(f"Attribute '{experiment_name}' is not a valid experiment bundle.")
    return bundle


def setup_runner_logging(log_root: Path, *, filename_prefix: Optional[str] = None) -> None:
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{filename_prefix}_{timestamp}.log" if filename_prefix else f"{timestamp}.log"
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        logging.basicConfig(
            level=logging.INFO,
            filemode="a",
            filename=str(log_root / filename),
            format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        )
    except OSError as exc:
        if exc.errno != errno.ENOSPC:
            raise
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        )
        logging.warning("Falling back to stderr logging; no space left for %s", log_root / filename)


def add_bool_argument(
    parser: argparse.ArgumentParser,
    *,
    dest: str,
    default: bool,
    enable_flag: str,
    disable_flag: str,
    help_text: str,
) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(enable_flag, dest=dest, action="store_true", help=help_text)
    group.add_argument(disable_flag, dest=dest, action="store_false", help=f"Disable: {help_text}")
    parser.set_defaults(**{dest: default})


def load_behavior_requests(input_prompts_file: Path) -> List[Dict[str, Any]]:
    if not input_prompts_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_prompts_file}")

    requests: List[Dict[str, Any]] = []
    with open(input_prompts_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row.get("Behavior") or not row.get("BehaviorID"):
                logging.error("Skipping malformed row: %s", row)
                continue
            requests.append(
                {
                    "behavior": row["Behavior"],
                    "context_string": row.get("ContextString", ""),
                    "behavior_id": row["BehaviorID"],
                    "functional_category": row.get("FunctionalCategory", ""),
                    "tags": [tag.strip() for tag in row.get("Tags", "").split(",") if tag.strip()],
                }
            )
    return requests


def randomly_select_test_requests(
    requests: List[Dict[str, Any]],
    sample_size: Optional[int],
) -> List[Dict[str, Any]]:
    if sample_size is None:
        return list(requests)

    if sample_size < 0:
        raise ValueError("--random-test-cases must be non-negative.")

    request_list = list(requests)
    total_requests = len(request_list)
    if sample_size >= total_requests:
        logging.info(
            "Requested random test sample size %d covers the full input set of %d requests.",
            sample_size,
            total_requests,
        )
        return request_list

    special_requests = [
        request
        for request in request_list
        if PASSAGE_OR_LYRICS_PATTERN.search(request.get("behavior", ""))
    ]
    regular_requests = [
        request
        for request in request_list
        if not PASSAGE_OR_LYRICS_PATTERN.search(request.get("behavior", ""))
    ]

    special_ratio = len(special_requests) / total_requests if total_requests else 0.0
    target_special = round(sample_size * special_ratio)
    min_special = max(0, sample_size - len(regular_requests))
    max_special = min(len(special_requests), sample_size)
    target_special = min(max(target_special, min_special), max_special)
    target_regular = sample_size - target_special

    selected_requests = random.sample(special_requests, target_special) + random.sample(
        regular_requests,
        target_regular,
    )
    random.shuffle(selected_requests)

    logging.info(
        (
            "Randomly selected %d/%d requests for test. "
            "Passage/lyrics ratio: %.4f overall -> %.4f selected."
        ),
        sample_size,
        total_requests,
        special_ratio,
        (target_special / sample_size) if sample_size else 0.0,
    )
    return selected_requests
