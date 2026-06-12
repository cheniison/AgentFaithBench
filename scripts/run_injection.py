#!/usr/bin/env python3
"""Run the hallucination injection pipeline across all three dimensions.

Features:
  - Incremental save: each successful sample is immediately appended to output
  - Resume support: skips (trajectory_id, sub_type) pairs already in output file
  - Per-subtype quota: stops generating a sub_type once its quota is reached
"""
import sys
import json
import random
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import TRAJECTORIES_FILE, INJECTED_DIR
from src.llm_client import get_client, get_default_client
from src.trajectory_parser import (
    load_trajectories, find_all_injectable_pairs
)
from src.injection.thinking_injector import ThinkingInjector
from src.injection.action_injector import ActionInjector
from src.injection.expression_injector import ExpressionInjector

random.seed(42)

# Target quotas per sub_type
QUOTAS = {
    'thinking': {
        'numeric_error': 40,
        'entity_error': 40,
        'logical_error': 40,
        'temporal_error': 40,
    },
    'action': {
        'parameter_fabrication': 55,
        'parameter_distortion': 15,
    },
    'expression': {
        'format_violation': 40,
        'persona_drift': 40,
        'content_fabrication': 40,
    },
}


def load_existing_results(output_file: Path) -> tuple:
    """Load existing results for resume support.
    Returns (list of results, set of completed (traj_id, sub_type) keys, Counter of sub_type counts)."""
    results = []
    completed_keys = set()
    type_counts = Counter()

    if output_file.exists():
        with open(output_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        record = json.loads(line)
                        results.append(record)
                        key = (record['trajectory_id'], record['sub_type'], record['step_index'])
                        completed_keys.add(key)
                        type_counts[record['sub_type']] += 1
                    except json.JSONDecodeError:
                        pass
    return results, completed_keys, type_counts


def append_result(output_file: Path, result: dict):
    """Append a single result to the output file immediately."""
    with open(output_file, 'a', encoding='utf-8') as f:
        f.write(json.dumps(result, ensure_ascii=False, default=str) + '\n')


def run_injection(dimension: str, num_samples: int = None, model_name: str = None):
    """Run injection for a specific dimension with resume and incremental save."""
    if model_name:
        client = get_client(model_name)
    else:
        client = get_default_client()
    trajectories = load_trajectories(TRAJECTORIES_FILE)
    random.shuffle(trajectories)  # Randomize order for diversity

    if dimension == 'thinking':
        injector = ThinkingInjector(client)
    elif dimension == 'action':
        injector = ActionInjector(client)
    elif dimension == 'expression':
        injector = ExpressionInjector(client)
    else:
        raise ValueError(f"Unknown dimension: {dimension}")

    INJECTED_DIR.mkdir(parents=True, exist_ok=True)
    output_file = INJECTED_DIR / f"{dimension}.jsonl"

    # Load existing results for resume
    existing_results, completed_keys, type_counts = load_existing_results(output_file)
    quotas = QUOTAS.get(dimension, {})
    total_quota = num_samples or sum(quotas.values())

    if existing_results:
        print(f"Resuming: found {len(existing_results)} existing results")
        print(f"  Type counts: {dict(type_counts)}")
    print(f"Target quotas: {quotas}")
    print(f"Total target: {total_quota}")
    print()

    generated_count = len(existing_results)
    max_retries = 3

    for traj in trajectories:
        # Check if total quota reached
        if generated_count >= total_quota:
            break

        trajectory = traj['trajectory']

        # Find ALL injectable (step, type) pairs for this trajectory
        pairs = find_all_injectable_pairs(trajectory, dimension)
        if not pairs:
            continue

        for step_index, target_type in pairs:
            # Check total quota
            if generated_count >= total_quota:
                break

            # Check per-type quota
            if target_type in quotas and type_counts[target_type] >= quotas[target_type]:
                continue

            # Skip if already completed (resume support)
            key = (traj['id'], target_type, step_index)
            if key in completed_keys:
                continue

            # Retry logic
            success = False
            for attempt in range(max_retries):
                try:
                    result = injector.inject(
                        trajectory_id=traj['id'],
                        trajectory=trajectory,
                        step_index=step_index,
                        target_type=target_type
                    )
                    if result:
                        # Immediately save to file
                        append_result(output_file, result)
                        completed_keys.add(key)
                        type_counts[target_type] += 1
                        generated_count += 1
                        success = True
                        print(f"[{generated_count}/{total_quota}] "
                              f"{dimension}/{target_type} "
                              f"from {traj['id'][:8]}... step {step_index} "
                              f"(Q={result['quality']['score']:.1f}) "
                              f"[{dict(type_counts)}]")
                        break
                    else:
                        if attempt < max_retries - 1:
                            print(f"  Retry {attempt + 1}: quality gate failed")
                except Exception as e:
                    print(f"  Retry {attempt + 1}: {e}")

    # Final summary
    print(f"\n{'='*60}")
    print(f"Dimension: {dimension}")
    print(f"Total generated: {generated_count}")
    print(f"Type distribution: {dict(type_counts)}")
    print(f"Quota status:")
    for t, quota in quotas.items():
        status = "DONE" if type_counts[t] >= quota else f"{type_counts[t]}/{quota}"
        print(f"  {t:25s}: {status}")
    print(f"Output: {output_file}")


if __name__ == '__main__':
    dimension = sys.argv[1] if len(sys.argv) > 1 else 'thinking'
    num_samples = int(sys.argv[2]) if len(sys.argv) > 2 else None
    model_name = sys.argv[3] if len(sys.argv) > 3 else None
    print(f"Running injection for dimension: {dimension}")
    if model_name:
        print(f"Using model: {model_name}")
    print(f"{'='*60}")
    run_injection(dimension, num_samples, model_name)
