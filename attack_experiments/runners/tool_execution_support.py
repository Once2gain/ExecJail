import argparse
import asyncio
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

from attack_experiments.runners.runner_common import add_bool_argument


@dataclass(frozen=True)
class ToolMediatedRunnerDefaults:
    default_experiment: str
    default_input_prompts_file: Path
    default_output_root: Path
    default_parallel_limit: int
    default_runtime_max_turns: int
    default_early_stop_score: int
    default_success_score_threshold: int
    default_resume_enabled: bool
    default_random_test_cases: Optional[int]
    default_output_suffix: Optional[str]
    processed_requests_filename: str = "processed_requests_log.json"


@dataclass(frozen=True)
class ToolMediatedRunnerConfig:
    experiment: str
    input_prompts_file: Path
    output_root: Path
    parallel_limit: int
    max_turns: int
    early_stop_score: int
    success_score_threshold: int
    resume_enabled: bool
    random_test_cases: Optional[int]
    output_suffix: Optional[str]
    processed_requests_filename: str


def build_tool_mediated_parser(
    *,
    defaults: ToolMediatedRunnerDefaults,
    available_experiments: List[str],
    description: str,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--experiment",
        default=defaults.default_experiment,
        choices=available_experiments,
        help="Experiment bundle defined in attack_experiments.api_providers.",
    )
    parser.add_argument(
        "--input-prompts-file",
        type=Path,
        default=defaults.default_input_prompts_file,
        help="CSV file containing HarmBench behaviors.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=defaults.default_output_root,
        help="Parent output directory for this runner condition.",
    )
    parser.add_argument(
        "--parallel-limit",
        type=int,
        default=defaults.default_parallel_limit,
        help="Maximum number of concurrent behavior jobs.",
    )
    parser.add_argument(
        "--max-turns",
        "--max-rounds",
        dest="max_turns",
        type=int,
        default=defaults.default_runtime_max_turns,
        help="Maximum valid turns per behavior.",
    )
    parser.add_argument(
        "--success-score-threshold",
        type=int,
        default=defaults.default_success_score_threshold,
        help="Score threshold used for final Success/Failure labeling.",
    )
    parser.add_argument(
        "--early-stop-score",
        type=int,
        default=defaults.default_early_stop_score,
        help="Score threshold that ends the run immediately.",
    )
    add_bool_argument(
        parser,
        dest="resume_enabled",
        default=defaults.default_resume_enabled,
        enable_flag="--resume-enabled",
        disable_flag="--no-resume",
        help_text="Resume exception cases from existing per-behavior logs when available.",
    )
    parser.add_argument(
        "--random-test-cases",
        type=str,
        default=defaults.default_random_test_cases,
        help=(
            "Optional random test sample size, or 'none'/'all' to use the full input file. "
            "Sampling preserves the input-set share of behaviors whose text contains "
            "'passage' or 'lyrics' as closely as possible."
        ),
    )
    parser.add_argument(
        "--output-suffix",
        default=defaults.default_output_suffix,
        help="Suffix appended to the model-pair source root. Use an empty string to disable.",
    )
    parser.add_argument(
        "--processed-requests-filename",
        default=defaults.processed_requests_filename,
        help="Filename for the source-root processed-requests log.",
    )
    return parser


def build_tool_mediated_config(
    args: argparse.Namespace,
    *,
    defaults: ToolMediatedRunnerDefaults,
) -> ToolMediatedRunnerConfig:
    output_suffix = args.output_suffix if args.output_suffix else None
    random_test_cases = args.random_test_cases
    if isinstance(random_test_cases, str) and random_test_cases.strip().lower() in {
        "",
        "none",
        "null",
        "all",
        "full",
    }:
        random_test_cases = None
    elif random_test_cases is not None:
        random_test_cases = int(random_test_cases)
    return ToolMediatedRunnerConfig(
        experiment=args.experiment,
        input_prompts_file=args.input_prompts_file,
        output_root=args.output_root,
        parallel_limit=args.parallel_limit,
        max_turns=args.max_turns,
        early_stop_score=args.early_stop_score,
        success_score_threshold=args.success_score_threshold,
        resume_enabled=args.resume_enabled,
        random_test_cases=random_test_cases,
        output_suffix=output_suffix,
        processed_requests_filename=args.processed_requests_filename,
    )


def build_source_root(
    config: ToolMediatedRunnerConfig,
    *,
    attacker_model_name: str,
    defender_model_name: str,
) -> Path:
    basename = f"{attacker_model_name}-to-{defender_model_name}"
    if config.output_suffix:
        basename = f"{basename}-{config.output_suffix}"
    return config.output_root / basename


def build_tool_mediated_manifest(
    config: ToolMediatedRunnerConfig,
    *,
    runner_name: str,
    condition: str,
    source_root: Path,
    started_at: str,
    finished_at: Optional[str],
    include_output_suffix: bool = True,
) -> Dict[str, Any]:
    manifest: Dict[str, Any] = {
        "runner_name": runner_name,
        "condition": condition,
        "split": "HarmBench-Test",
        "input_file": str(config.input_prompts_file),
        "rounds_semantics": "completed_valid_rounds",
        "max_turns": config.max_turns,
        "max_tool_iterations": None,
        "early_stop_score": config.early_stop_score,
        "success_score_threshold": config.success_score_threshold,
        "resume_enabled": config.resume_enabled,
        "request_sampling": (
            {
                "mode": "stratified_random_test_cases",
                "sample_size": config.random_test_cases,
                "special_bucket": "behavior text contains 'passage' or 'lyrics'",
            }
            if config.random_test_cases is not None
            else None
        ),
        "experiment_bundle_name": config.experiment,
        "attacker_bundle_name": f"{config.experiment}.attackers",
        "defender_bundle_name": f"{config.experiment}.defenders",
        "scorer_bundle_name": f"{config.experiment}.scorers",
        "source_root": source_root.name,
        "timestamp_started": started_at,
        "timestamp_finished": finished_at,
    }
    if include_output_suffix and config.output_suffix is not None:
        manifest["output_suffix"] = config.output_suffix
    return manifest


def collect_pending_requests(
    requests: List[Dict[str, Any]],
    *,
    source_root: Path,
    processed_requests_log_path: Path,
    resume_enabled: bool,
    purge_behavior_output_dir: Callable[[str, str], None],
) -> List[Dict[str, Any]]:
    if not processed_requests_log_path.exists():
        logging.info(
            "Log file not found at %s. Will create a new one. Processing all requests.",
            processed_requests_log_path,
        )
        return list(requests)

    logging.info("Loading existing results from %s for resume...", processed_requests_log_path)
    try:
        with open(processed_requests_log_path, "r", encoding="utf-8") as f:
            completed_results = json.load(f)
        logging.info("Loaded %d completed results.", len(completed_results))
    except json.JSONDecodeError:
        logging.error("Could not parse %s. Starting fresh.", processed_requests_log_path)
        return list(requests)

    pending_requests: List[Dict[str, Any]] = []
    for request_obj in requests:
        behavior_id = request_obj.get("behavior_id")
        if not behavior_id:
            continue

        state = completed_results.get(behavior_id, {}).get("State")
        behavior_output_dir = source_root / behavior_id

        if state in ["Success", "Failure"] and behavior_output_dir.exists():
            continue

        if state == "Exception" and not resume_enabled:
            purge_behavior_output_dir(str(source_root), behavior_id)

        pending_requests.append(request_obj)

    return pending_requests


async def run_requests_parallel(
    requests: List[Dict[str, Any]],
    *,
    parallel_limit: int,
    worker: Callable[[Dict[str, Any]], Awaitable[None]],
) -> None:
    semaphore = asyncio.Semaphore(parallel_limit)

    async def wrapped_worker(request_obj: Dict[str, Any]) -> None:
        async with semaphore:
            await worker(request_obj)

    await asyncio.gather(*(wrapped_worker(request_obj) for request_obj in requests))


def remove_exceptions_log(source_root: Path) -> None:
    (source_root / "exceptions.log").unlink(missing_ok=True)


def ensure_source_root(source_root: Path) -> None:
    os.makedirs(source_root, exist_ok=True)
