#!/usr/bin/env python3
"""Run hallucination detection evaluation across dimensions, models, and settings.

Usage:
    python run_detection.py thinking deepseek-v3.2 A    # Setting A: step-level
    python run_detection.py thinking deepseek-v3.2 B    # Setting B: trajectory-level
    python run_detection.py all all A                   # all models × all dims, Setting A
    python run_detection.py all all all                 # all models × all dims × all settings
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import INJECTED_DIR, DETECTION_DIR
from src.llm_client import get_client, CLIENT_REGISTRY
from src.detection.detector import HallucinationDetector
from src.detection.evaluator import Evaluator

ALL_DIMENSIONS = ['thinking', 'action', 'expression']
ALL_SETTINGS = ['A', 'B']


def prepare_detection_samples(injected_file: Path) -> tuple:
    """Convert injected data into detection samples (gold + hallucinated pairs).

    For each injected record, produces TWO samples:
      1. Gold: the original faithful step in context → should be detected as faithful
      2. Hallu: the hallucinated step in context → should be detected as unfaithful

    This ensures detectors are evaluated on both recall (catching hallucinations)
    and precision (not false-flagging faithful content).
    """
    samples = []
    ground_truth = []

    with open(injected_file, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)

            upstream_len = len(record['context']['upstream'])
            target_absolute_index = upstream_len

            # Gold sample (faithful)
            samples.append({
                'id': record['id'] + '_gold',
                'dimension': record['dimension'],
                'context': record['context'],
                'target_step': record['original'],
            })
            ground_truth.append({
                'is_faithful': True,
                'hallucination_type': None,
                'ground_truth_fragment': None,
                'target_step_index': target_absolute_index,
            })

            # Hallucinated sample
            samples.append({
                'id': record['id'] + '_hallu',
                'dimension': record['dimension'],
                'context': record['context'],
                'target_step': record['hallucinated'],
            })
            ground_truth.append({
                'is_faithful': False,
                'hallucination_type': record['sub_type'],
                'ground_truth_fragment': record.get('verification', {}).get('details', ''),
                'target_parameter': record.get('hallucinated', {}).get('target_parameter', ''),
                'target_step_index': target_absolute_index,
            })

    return samples, ground_truth


def run_detection(dimension: str, model_name: str, setting: str = 'A'):
    """Run detection for one model on one dimension with specified setting.
    Supports sample-level resume: saves progress incrementally."""
    client = get_client(model_name)
    detector = HallucinationDetector(client, setting=setting)
    evaluator = Evaluator()

    injected_file = INJECTED_DIR / f"{dimension}.jsonl"
    if not injected_file.exists():
        print(f"  No injected data for '{dimension}'. Skipping.")
        return None

    DETECTION_DIR.mkdir(parents=True, exist_ok=True)
    output_file = DETECTION_DIR / f"{model_name}_{dimension}_setting{setting}.jsonl"
    progress_file = DETECTION_DIR / f"{model_name}_{dimension}_setting{setting}.progress"

    samples, ground_truth = prepare_detection_samples(injected_file)

    # Resume support: load existing progress
    predictions = []
    start_index = 0
    if progress_file.exists():
        with open(progress_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    predictions.append(json.loads(line))
        start_index = len(predictions)
        if start_index >= len(samples):
            print(f"  Already complete ({start_index}/{len(samples)}). Skipping.")
            # Finalize: write output and clean progress
            _finalize_results(output_file, progress_file, dimension, model_name, setting,
                            predictions, ground_truth, evaluator)
            return _compute_final_metrics(predictions, ground_truth, dimension, evaluator)
        print(f"  Resuming from sample {start_index}/{len(samples)}...")
    else:
        print(f"  Evaluating {len(samples)} samples ({len(samples)//2} pairs) [Setting {setting}]...")

    # Open progress file in append mode
    with open(progress_file, 'a', encoding='utf-8') as pf:
        for i in range(start_index, len(samples)):
            sample = samples[i]
            try:
                result = detector.detect(sample)
                predictions.append(result)
            except Exception as e:
                print(f"    [{i+1}] Error: {e}")
                result = {
                    'is_faithful': True,
                    'hallucination_type': None,
                    'localization': None,
                    'explanation': f'Error: {e}'
                }
                predictions.append(result)

            # Save every prediction immediately
            pf.write(json.dumps(result, ensure_ascii=False, default=str) + '\n')
            pf.flush()

            if (i + 1) % 20 == 0:
                status = "FAITHFUL" if result['is_faithful'] else f"HALLU({result['hallucination_type']})"
                print(f"    [{i+1}/{len(samples)}] {status}")

    # Finalize: write final output and remove progress file
    metrics = _finalize_results(output_file, progress_file, dimension, model_name, setting,
                               predictions, ground_truth, evaluator)
    return metrics


def _compute_final_metrics(predictions, ground_truth, dimension, evaluator):
    """Compute all metrics from predictions and ground truth."""
    metrics = evaluator.compute_all_metrics(predictions, ground_truth, dimension)

    gold_faithful_scores = []
    hallu_faithful_scores = []
    for pred, gt in zip(predictions, ground_truth):
        score = 1.0 if pred['is_faithful'] else 0.0
        if gt['is_faithful']:
            gold_faithful_scores.append(score)
        else:
            hallu_faithful_scores.append(score)

    prg = evaluator.compute_prg(gold_faithful_scores, hallu_faithful_scores)
    metrics['PRG'] = round(prg, 3)
    return metrics


def _finalize_results(output_file, progress_file, dimension, model_name, setting,
                     predictions, ground_truth, evaluator):
    """Write final output, compute metrics, clean up progress file."""
    metrics = _compute_final_metrics(predictions, ground_truth, dimension, evaluator)

    output_data = {
        'dimension': dimension,
        'detector': model_name,
        'setting': setting,
        'metrics': metrics,
        'predictions': predictions,
        'ground_truth': ground_truth,
    }
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2, default=str)

    # Remove progress file after successful finalization
    if progress_file.exists():
        progress_file.unlink()

    return metrics


def main():
    dimension_arg = sys.argv[1] if len(sys.argv) > 1 else 'thinking'
    model_arg = sys.argv[2] if len(sys.argv) > 2 else 'deepseek-v3.2'
    setting_arg = sys.argv[3] if len(sys.argv) > 3 else 'A'

    # Resolve dimensions
    dimensions = ALL_DIMENSIONS if dimension_arg == 'all' else [dimension_arg]

    # Resolve models
    model_names = list(CLIENT_REGISTRY.keys()) if model_arg == 'all' else [model_arg]

    # Resolve settings
    settings = ALL_SETTINGS if setting_arg.lower() == 'all' else [setting_arg.upper()]

    print(f"Detection Evaluation")
    print(f"  Dimensions: {dimensions}")
    print(f"  Models:     {model_names}")
    print(f"  Settings:   {settings}")
    print(f"{'='*60}")

    # Run all combinations
    all_metrics = {}
    for setting in settings:
        for model_name in model_names:
            print(f"\n{'─'*60}")
            print(f"Model: {model_name} | Setting: {setting}")
            print(f"{'─'*60}")
            for dimension in dimensions:
                print(f"\n  [{model_name}|{setting}] {dimension}:")
                metrics = run_detection(dimension, model_name, setting)
                if metrics:
                    all_metrics[(model_name, dimension, setting)] = metrics
                    for k, v in metrics.items():
                        print(f"    {k:15s}: {v}")

    # Print summary table
    if all_metrics:
        print(f"\n\n{'='*90}")
        print(f"SUMMARY")
        print(f"{'='*90}")
        header = f"{'Model':<18} {'Dim':<12} {'Set':<5} {'FD-Acc(G)':<10} {'FD-Acc(H)':<10} {'FD-Acc(A)':<10} {'Ident.F1':<10} {'Loc':<8} {'PRG':<8}"
        print(header)
        print('-' * 90)
        for (model, dim, setting), m in sorted(all_metrics.items()):
            loc_key = {'thinking': 'S-Loc', 'action': 'P-Loc', 'expression': 'Sp-Loc'}.get(dim, 'Loc')
            loc_val = m.get(loc_key, '-')
            print(f"{model:<18} {dim:<12} {setting:<5} {m.get('FD-Acc(G)', '-'):<10} {m.get('FD-Acc(H)', '-'):<10} "
                  f"{m.get('FD-Acc(A)', '-'):<10} {m.get('Ident.F1', '-'):<10} {loc_val:<8} {m.get('PRG', '-'):<8}")


if __name__ == '__main__':
    main()
