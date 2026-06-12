THINKING_ALIGNMENT_PROMPT = """You are analyzing a reasoning step within an agent's trajectory to identify its faithfulness anchors.

## Preceding Context
{upstream_context}

## Target Reasoning Step
{target_step}

## Task
Identify the grounding facts and logical dependencies that this reasoning step should be faithful to.

Output JSON:
```json
{{
  "anchor_facts": ["fact1 from context that this step relies on", "fact2", ...],
  "logical_dependencies": ["which preceding reasoning conclusions this step builds upon"],
  "key_claims": ["the main factual/logical claims made in this step"]
}}
```"""


THINKING_INJECTION_PROMPT = """You are an expert at introducing subtle reasoning errors into agent thinking processes.

## Preceding Context (for reference only — do NOT modify)
{upstream_context}

## ===== TARGET STEP TO MODIFY (you MUST select a fragment from WITHIN this text) =====
{target_step}
## ===== END OF TARGET STEP =====

## Hallucination Type to Inject
{hallucination_type}

Available types:
- numeric_error: Change a number, calculation, or quantitative value
- entity_error: Substitute an entity, name, path, identifier, or concept
- logical_error: Break a causal/deductive relationship or make an invalid inference
- temporal_error: Disrupt sequence, ordering, or temporal relationship

## Anchor Facts (must be violated)
{anchor_facts}

## Critical Constraints
1. The `original_fragment` MUST be copied EXACTLY (character for character) from the TARGET STEP above — NOT from the preceding context. Double-check that your chosen fragment exists between the ===== markers.
2. Change as FEW words/characters as possible — only the fragment containing the error
3. The modification must contradict at least one anchor fact
4. The error should be plausible — not obviously wrong

Output JSON:
```json
{{
  "original_fragment": "exact substring copied from the TARGET STEP above",
  "modified_fragment": "the replacement text with the hallucination injected",
  "strategy": "the specific strategy used (e.g., numeric_error)",
  "explanation": "why this modification breaks faithfulness to the anchor"
}}
```"""
