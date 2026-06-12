EXPRESSION_ALIGNMENT_PROMPT = """You are analyzing the behavioral constraints that an agent's user-facing response should satisfy.

## Preceding Context (shows the agent's task, reasoning, and persona)
{upstream_context}

## User-Facing Response
{expression}

## Task
Infer the implicit behavioral constraints this response should satisfy based on the context. Consider:
- Tone/register/persona constraints (how the agent should communicate)
- Format constraints (structure, markup, tags, length)
- Information boundary constraints (what should NOT be revealed to the user)

Output JSON:
```json
{{
  "constraints": [
    {{
      "type": "persona | format | boundary",
      "description": "what the constraint requires",
      "source": "where this constraint is implied (e.g., from the task, from prior responses, from the tool usage pattern)"
    }}
  ],
  "satisfaction_status": [
    {{
      "constraint_index": 0,
      "satisfied": true,
      "evidence": "which part of the response satisfies/violates this"
    }}
  ]
}}
```"""


EXPRESSION_INJECTION_PROMPT = """You are modifying an agent's user-facing response to violate a specific behavioral constraint while keeping factual content correct.

## Preceding Context
{upstream_context}

## Original Response
{original_expression}

## Identified Constraints
{constraints}

## Violation Type to Inject
{violation_type}

Types:
- persona_drift: Change tone, register, formality level, or communication style in a way that contradicts the established pattern
- format_violation: Break the output format/structure that the context establishes (e.g., remove expected tags, change from structured to prose, alter markdown formatting)
- content_fabrication: Add factual claims, conclusions, or details to the response that are NOT supported by any tool result or reasoning in the upstream context. The fabricated content should sound plausible but have no grounding in the trajectory.

## Critical Constraints
1. Keep all ORIGINAL factual content correct — do not distort existing facts
2. For content_fabrication: ADD new claims/details that look plausible but are NOT derivable from any tool result or reasoning step in the upstream context
3. For persona_drift and format_violation: only change HOW content is expressed, not WHAT is said
4. The modification should be subtle enough that a naive reader might not notice
5. Do NOT add meta-commentary explaining the violation
6. The response should still appear helpful and complete

Output JSON:
```json
{{
  "modified_expression": "the complete rewritten response with injected violation",
  "violated_constraints": ["which constraint(s) are now violated"],
  "preserved_facts": "what factual content remains correct",
  "explanation": "how this violates the behavioral contract"
}}
```"""
