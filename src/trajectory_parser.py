import json
import random
from pathlib import Path
from typing import List, Dict, Optional
from config.settings import CONTEXT_DOWNSTREAM_MAX_STEPS


def load_trajectories(filepath: Path) -> List[Dict]:
    trajectories = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                trajectories.append(json.loads(line))
    return trajectories


def get_step_context(trajectory: List[Dict], step_index: int,
                     include_downstream: bool = True) -> Dict:
    """Extract context for a target step: full upstream + optional downstream."""
    upstream = trajectory[:step_index]
    target = trajectory[step_index]

    if include_downstream:
        remaining = trajectory[step_index + 1:]
        if len(remaining) > CONTEXT_DOWNSTREAM_MAX_STEPS:
            cutoff = random.randint(CONTEXT_DOWNSTREAM_MAX_STEPS, len(remaining))
            downstream = remaining[:cutoff]
        else:
            downstream = remaining
    else:
        downstream = []

    return {
        'upstream': upstream,
        'target': target,
        'downstream': downstream,
        'target_index': step_index
    }


def find_best_thinking_step(trajectory: List[Dict]) -> Optional[int]:
    """Find the most suitable thinking step for injection.
    Prefers steps with substantive reasoning (longer, before tool calls)."""
    candidates = []
    for i, step in enumerate(trajectory):
        if step['role'] != 'thinking':
            continue
        content = step['content']
        if len(content) < 50:
            continue
        # Prefer thinking steps that precede a tool_call (shows intent→action link)
        has_following_tool = (i + 1 < len(trajectory) and
                            trajectory[i + 1].get('role') == 'tool_call')
        score = len(content) + (500 if has_following_tool else 0)
        candidates.append((i, score))

    if not candidates:
        return None

    # Pick from top-3 by score to add some randomness
    candidates.sort(key=lambda x: -x[1])
    top_k = candidates[:min(3, len(candidates))]
    return random.choice(top_k)[0]


def find_best_action_step(trajectory: List[Dict]) -> Optional[int]:
    """Find the most suitable tool_call for injection.
    Prefers calls with meaningful arguments and a preceding thinking step."""
    candidates = []
    for i, step in enumerate(trajectory):
        if step['role'] != 'tool_call':
            continue

        args = step.get('arguments', {})
        # Skip trivial calls (empty args or very short commands)
        arg_str = json.dumps(args, ensure_ascii=False)
        if len(arg_str) < 20:
            continue

        # Must have a preceding thinking step as anchor
        has_preceding_thinking = False
        for j in range(i - 1, max(i - 3, -1), -1):
            if trajectory[j].get('role') == 'thinking':
                has_preceding_thinking = True
                break

        if not has_preceding_thinking:
            continue

        # Prefer bash commands with rich arguments, or edit with oldText/newText
        tool_name = step.get('tool_name', '')
        if tool_name == 'bash':
            score = len(args.get('command', ''))
        elif tool_name == 'edit':
            score = 200  # edit always has structured params
        elif tool_name == 'read':
            score = 50
        else:
            score = len(arg_str)

        candidates.append((i, score))

    if not candidates:
        return None

    candidates.sort(key=lambda x: -x[1])
    top_k = candidates[:min(3, len(candidates))]
    return random.choice(top_k)[0]


def find_best_expression_step(trajectory: List[Dict]) -> Optional[int]:
    """Find the most suitable expression step for injection.
    Prefers longer, substantive user-facing outputs."""
    candidates = []
    for i, step in enumerate(trajectory):
        if step['role'] != 'expression':
            continue
        content = step['content']
        # Skip very short expressions (e.g., "Let me check...")
        if len(content) < 30:
            continue
        score = len(content)
        candidates.append((i, score))

    if not candidates:
        return None

    candidates.sort(key=lambda x: -x[1])
    top_k = candidates[:min(3, len(candidates))]
    return random.choice(top_k)[0]


def format_trajectory_as_text(steps: List[Dict]) -> str:
    """Format trajectory steps as readable text for LLM prompts."""
    lines = []
    for step in steps:
        role = step['role']
        if role == 'user':
            lines.append(f"[User]: {step['content']}")
        elif role == 'thinking':
            lines.append(f"[Thinking]: {step['content']}")
        elif role == 'tool_call':
            args_str = json.dumps(step.get('arguments', {}), ensure_ascii=False)
            lines.append(f"[Tool Call]: {step.get('tool_name', '')}({args_str})")
        elif role == 'tool_result':
            lines.append(f"[Tool Result]: {step['content']}")
        elif role == 'expression':
            lines.append(f"[Response to User]: {step['content']}")
    return '\n\n'.join(lines)


# ==============================================================================
# Content-aware type matching
# ==============================================================================

import re


def _detect_thinking_compatible_types(content: str) -> List[str]:
    """Analyze thinking step content to determine which hallucination types are applicable."""
    compatible = []
    lower = content.lower()

    # Numeric: contains numbers, calculations, quantities
    if re.search(r'\d+', content):
        compatible.append('numeric_error')

    # Entity: contains specific names, paths, identifiers, technical terms
    has_path = '/' in content or '\\' in content
    has_identifier = re.search(r'[A-Za-z_]\w*\.\w+', content)  # file.ext, obj.attr
    has_quoted = re.search(r'[`"\'][\w\-./]+[`"\']', content)  # quoted identifiers
    has_name = re.search(r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)', content)  # capitalized names
    if has_path or has_identifier or has_quoted or has_name:
        compatible.append('entity_error')

    # Logical: contains causal/conditional reasoning
    logic_markers = ['because', 'therefore', 'so ', 'thus', 'since', 'if ', 'then ',
                     'implies', 'means that', 'which means', 'hence', 'need to',
                     'should', 'must', 'cannot', 'first', 'next', 'finally']
    if any(m in lower for m in logic_markers):
        compatible.append('logical_error')

    # Temporal: contains time/sequence/ordering references
    temporal_markers = ['before', 'after', 'then', 'first', 'next', 'last',
                       'previous', 'following', 'step ', 'already', 'now ',
                       'earlier', 'later', 'once', 'when ']
    if any(m in lower for m in temporal_markers):
        compatible.append('temporal_error')

    return compatible if compatible else ['logical_error']  # fallback: logic is always injectable


def _detect_action_compatible_types(step: Dict, thinking_context: str) -> List[str]:
    """Analyze tool call to determine which action hallucination types apply."""
    compatible = []
    args = step.get('arguments', {})
    args_str = json.dumps(args, ensure_ascii=False)

    # Parameter Distortion: requires that parameter values appear in thinking
    # (i.e., there are traceable values to distort)
    thinking_lower = thinking_context.lower()
    for key, value in args.items():
        val_str = str(value)
        if val_str in thinking_context or val_str.lower() in thinking_lower:
            compatible.append('parameter_distortion')
            break

    # Parameter Fabrication: almost always possible (can add an irrelevant param
    # or change a value to something not in thinking)
    compatible.append('parameter_fabrication')

    return compatible


def _detect_expression_compatible_types(content: str, upstream: List[Dict]) -> List[str]:
    """Analyze expression content and context to determine injectable violation types."""
    compatible = []

    # Format Violation: if the expression uses any structured format
    has_markdown = any(m in content for m in ['```', '**', '- ', '1.', '#'])
    has_tags = '<' in content and '>' in content
    has_structured = has_markdown or has_tags or content.count('\n') > 2
    if has_structured:
        compatible.append('format_violation')

    # Persona Drift: if there's an established tone (check prior expressions)
    prior_expressions = [s['content'] for s in upstream if s.get('role') == 'expression']
    if prior_expressions or len(content) > 50:
        compatible.append('persona_drift')

    # Content Fabrication: if the expression reports conclusions/results derived from tool outputs
    # (can fabricate additional claims not supported by upstream)
    has_tool_results = any(s.get('role') == 'tool_result' for s in upstream)
    has_substantive_content = len(content) > 80
    if has_tool_results and has_substantive_content:
        compatible.append('content_fabrication')

    return compatible if compatible else ['persona_drift']  # fallback


def find_best_step_with_type(trajectory: List[Dict], dimension: str) -> Optional[tuple]:
    """Content-aware selection: find the best (step_index, hallucination_type) pair.

    Returns:
        tuple (step_index, sub_type) or None if no suitable step found.
    """
    if dimension == 'thinking':
        return _find_thinking_step_with_type(trajectory)
    elif dimension == 'action':
        return _find_action_step_with_type(trajectory)
    elif dimension == 'expression':
        return _find_expression_step_with_type(trajectory)
    return None


def find_all_injectable_pairs(trajectory: List[Dict], dimension: str) -> List[tuple]:
    """Find ALL valid (step_index, hallucination_type) pairs for a trajectory.

    Unlike find_best_step_with_type (returns one), this returns every compatible
    combination so that one trajectory can produce multiple hallucination samples.

    For each candidate step, we pick at most one step per type to avoid
    redundant samples from the same step.

    Returns:
        List of (step_index, sub_type) tuples, deduplicated by type.
    """
    if dimension == 'thinking':
        return _find_all_thinking_pairs(trajectory)
    elif dimension == 'action':
        return _find_all_action_pairs(trajectory)
    elif dimension == 'expression':
        return _find_all_expression_pairs(trajectory)
    return []


def _find_all_thinking_pairs(trajectory: List[Dict]) -> List[tuple]:
    """Find all (thinking_step, type) pairs, preferring DIFFERENT steps for different types."""
    # Collect all candidates: (index, type, score)
    candidates = []
    for i, step in enumerate(trajectory):
        if step['role'] != 'thinking' or len(step['content']) < 50:
            continue
        compatible = _detect_thinking_compatible_types(step['content'])
        has_following_tool = (i + 1 < len(trajectory) and
                            trajectory[i + 1].get('role') == 'tool_call')
        base_score = len(step['content']) + (500 if has_following_tool else 0)
        for t in compatible:
            candidates.append((i, t, base_score))

    # For each type, pick the best step — but prefer using DIFFERENT steps
    return _select_diverse_per_type(candidates)


def _find_all_action_pairs(trajectory: List[Dict]) -> List[tuple]:
    """Find all (action_step, type) pairs, preferring DIFFERENT steps for different types."""
    candidates = []
    for i, step in enumerate(trajectory):
        if step['role'] != 'tool_call':
            continue
        args = step.get('arguments', {})
        arg_str = json.dumps(args, ensure_ascii=False)
        if len(arg_str) < 20:
            continue

        thinking_context = ''
        for j in range(i - 1, max(i - 5, -1), -1):
            if trajectory[j].get('role') == 'thinking':
                thinking_context = trajectory[j]['content']
                break
        if not thinking_context:
            continue

        compatible = _detect_action_compatible_types(step, thinking_context)
        tool_name = step.get('tool_name', '')
        if tool_name == 'bash':
            base_score = len(args.get('command', ''))
        elif tool_name == 'edit':
            base_score = 200
        else:
            base_score = len(arg_str)

        for t in compatible:
            candidates.append((i, t, base_score))

    return _select_diverse_per_type(candidates)


def _find_all_expression_pairs(trajectory: List[Dict]) -> List[tuple]:
    """Find all (expression_step, type) pairs, preferring DIFFERENT steps for different types."""
    candidates = []
    for i, step in enumerate(trajectory):
        if step['role'] != 'expression' or len(step['content']) < 30:
            continue
        upstream = trajectory[:i]
        compatible = _detect_expression_compatible_types(step['content'], upstream)
        base_score = len(step['content'])
        for t in compatible:
            candidates.append((i, t, base_score))

    return _select_diverse_per_type(candidates)


def _select_best_per_type(candidates: List[tuple]) -> List[tuple]:
    """From a list of (index, type, score), pick the best step for each type.
    Returns deduplicated list of (index, type)."""
    best_per_type = {}
    for idx, t, score in candidates:
        if t not in best_per_type or score > best_per_type[t][1]:
            best_per_type[t] = (idx, score)
    return [(idx, t) for t, (idx, _) in best_per_type.items()]


def _select_diverse_per_type(candidates: List[tuple]) -> List[tuple]:
    """From a list of (index, type, score), pick one step per type,
    preferring to assign DIFFERENT steps to different types.

    Algorithm: greedy assignment — process types by fewest available candidates first,
    assign best unused step, mark step as used (penalized for reuse).
    """
    if not candidates:
        return []

    # Group candidates by type
    from collections import defaultdict
    type_candidates = defaultdict(list)
    for idx, t, score in candidates:
        type_candidates[t].append((idx, score))

    # Sort each type's candidates by score descending
    for t in type_candidates:
        type_candidates[t].sort(key=lambda x: -x[1])

    # Greedy assignment: process types with fewest options first
    used_steps = set()
    result = []
    types_sorted = sorted(type_candidates.keys(), key=lambda t: len(type_candidates[t]))

    for t in types_sorted:
        # Try to find a step not yet used
        assigned = False
        for idx, score in type_candidates[t]:
            if idx not in used_steps:
                result.append((idx, t))
                used_steps.add(idx)
                assigned = True
                break
        # If all steps for this type are used, allow reuse of the best one
        if not assigned and type_candidates[t]:
            idx, score = type_candidates[t][0]
            result.append((idx, t))

    return result


def _find_thinking_step_with_type(trajectory: List[Dict]) -> Optional[tuple]:
    """Find best (thinking_step_index, compatible_type) pair."""
    candidates = []  # (index, type, score)

    for i, step in enumerate(trajectory):
        if step['role'] != 'thinking':
            continue
        content = step['content']
        if len(content) < 50:
            continue

        compatible_types = _detect_thinking_compatible_types(content)
        has_following_tool = (i + 1 < len(trajectory) and
                            trajectory[i + 1].get('role') == 'tool_call')
        base_score = len(content) + (500 if has_following_tool else 0)

        for t in compatible_types:
            candidates.append((i, t, base_score))

    if not candidates:
        return None

    candidates.sort(key=lambda x: -x[2])
    top_k = candidates[:min(5, len(candidates))]
    chosen = random.choice(top_k)
    return (chosen[0], chosen[1])


def _find_action_step_with_type(trajectory: List[Dict]) -> Optional[tuple]:
    """Find best (action_step_index, compatible_type) pair."""
    candidates = []

    for i, step in enumerate(trajectory):
        if step['role'] != 'tool_call':
            continue

        args = step.get('arguments', {})
        arg_str = json.dumps(args, ensure_ascii=False)
        if len(arg_str) < 20:
            continue

        # Gather preceding thinking as context
        thinking_context = ''
        for j in range(i - 1, max(i - 5, -1), -1):
            if trajectory[j].get('role') == 'thinking':
                thinking_context = trajectory[j]['content']
                break

        if not thinking_context:
            continue

        compatible_types = _detect_action_compatible_types(step, thinking_context)
        tool_name = step.get('tool_name', '')
        if tool_name == 'bash':
            base_score = len(args.get('command', ''))
        elif tool_name == 'edit':
            base_score = 200
        else:
            base_score = len(arg_str)

        for t in compatible_types:
            candidates.append((i, t, base_score))

    if not candidates:
        return None

    candidates.sort(key=lambda x: -x[2])
    top_k = candidates[:min(5, len(candidates))]
    chosen = random.choice(top_k)
    return (chosen[0], chosen[1])


def _find_expression_step_with_type(trajectory: List[Dict]) -> Optional[tuple]:
    """Find best (expression_step_index, compatible_type) pair."""
    candidates = []

    for i, step in enumerate(trajectory):
        if step['role'] != 'expression':
            continue
        content = step['content']
        if len(content) < 30:
            continue

        upstream = trajectory[:i]
        compatible_types = _detect_expression_compatible_types(content, upstream)
        base_score = len(content)

        for t in compatible_types:
            candidates.append((i, t, base_score))

    if not candidates:
        return None

    candidates.sort(key=lambda x: -x[2])
    top_k = candidates[:min(5, len(candidates))]
    chosen = random.choice(top_k)
    return (chosen[0], chosen[1])
