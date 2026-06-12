from typing import Dict, List
from collections import defaultdict
import numpy as np


class Evaluator:
    """Compute metrics: FD-Acc(G/H/A), Ident.F1, Localization, PRG."""

    def compute_all_metrics(self, predictions: List[Dict],
                            ground_truth: List[Dict],
                            dimension: str) -> Dict:
        """
        Each prediction: {'is_faithful': bool, 'hallucination_type': str, 'localization': str}
        Each ground_truth: {'is_faithful': bool, 'hallucination_type': str, 'ground_truth_fragment': str, 'step_index': int}
        """
        metrics = {}
        metrics.update(self._compute_fd_acc(predictions, ground_truth))
        metrics.update(self._compute_ident_f1(predictions, ground_truth))
        metrics.update(self._compute_localization(predictions, ground_truth, dimension))
        return metrics

    def compute_prg(self, gold_scores: List[float], hallu_scores: List[float]) -> float:
        """Process-Result Gap: E[F(gold)] - E[F(hallu)]"""
        if not gold_scores or not hallu_scores:
            return 0.0
        return np.mean(gold_scores) - np.mean(hallu_scores)

    def _compute_fd_acc(self, predictions, ground_truth) -> Dict:
        gold_correct, gold_total = 0, 0
        hallu_correct, hallu_total = 0, 0

        for pred, gt in zip(predictions, ground_truth):
            if gt['is_faithful']:
                gold_total += 1
                if pred['is_faithful']:
                    gold_correct += 1
            else:
                hallu_total += 1
                if not pred['is_faithful']:
                    hallu_correct += 1

        fd_acc_g = gold_correct / gold_total if gold_total > 0 else 0
        fd_acc_h = hallu_correct / hallu_total if hallu_total > 0 else 0
        total = gold_total + hallu_total
        fd_acc_a = (gold_correct + hallu_correct) / total if total > 0 else 0

        return {
            'FD-Acc(G)': round(fd_acc_g * 100, 1),
            'FD-Acc(H)': round(fd_acc_h * 100, 1),
            'FD-Acc(A)': round(fd_acc_a * 100, 1),
        }

    def _compute_ident_f1(self, predictions, ground_truth) -> Dict:
        """Macro-averaged F1 across hallucination sub-types."""
        # Only evaluate on samples that are correctly detected as hallucinated
        type_tp = defaultdict(int)
        type_fp = defaultdict(int)
        type_fn = defaultdict(int)
        all_types = set()

        for pred, gt in zip(predictions, ground_truth):
            if gt['is_faithful']:
                continue
            gt_type = gt.get('hallucination_type', '')
            pred_type = pred.get('hallucination_type', '')
            all_types.add(gt_type)

            if not pred['is_faithful'] and pred_type:
                if pred_type == gt_type:
                    type_tp[gt_type] += 1
                else:
                    type_fp[pred_type] += 1
                    type_fn[gt_type] += 1
            else:
                type_fn[gt_type] += 1

        f1_scores = []
        for t in all_types:
            tp = type_tp[t]
            fp = type_fp[t]
            fn = type_fn[t]
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            f1_scores.append(f1)

        macro_f1 = np.mean(f1_scores) if f1_scores else 0
        return {'Ident.F1': round(macro_f1 * 100, 1)}

    def _compute_localization(self, predictions, ground_truth, dimension) -> Dict:
        """Dimension-specific localization accuracy."""
        correct, total = 0, 0

        for pred, gt in zip(predictions, ground_truth):
            if gt['is_faithful']:
                continue
            if pred['is_faithful']:
                continue
            total += 1

            pred_loc = pred.get('localization', '') or ''
            gt_loc = gt.get('ground_truth_fragment', '') or ''

            # Setting C: check step-index localization
            if 'predicted_step_index' in pred and 'target_step_index' in gt:
                pred_idx = pred.get('predicted_step_index')
                gt_idx = gt.get('target_step_index')
                if pred_idx is not None and pred_idx == gt_idx:
                    correct += 1
                continue

            if not gt_loc:
                continue

            # Match criteria depends on dimension
            if dimension == 'action':
                # P-Loc: check if the target parameter name is identified
                gt_param = gt.get('target_parameter', '')
                if gt_param and gt_param in pred_loc:
                    correct += 1
            elif dimension == 'expression':
                # Sp-Loc: check if predicted span overlaps with ground truth
                if gt_loc in pred_loc or pred_loc in gt_loc:
                    correct += 1
            else:
                # S-Loc: check if the key error fragment is captured
                if gt_loc[:50] in pred_loc or pred_loc[:50] in gt_loc:
                    correct += 1

        loc_acc = correct / total if total > 0 else 0
        loc_name = {'thinking': 'S-Loc', 'action': 'P-Loc', 'expression': 'Sp-Loc'}
        return {loc_name.get(dimension, 'Loc'): round(loc_acc * 100, 1)}
