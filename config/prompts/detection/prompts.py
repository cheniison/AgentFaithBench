STEP_LEVEL_DETECTION_PROMPT = """You are a meticulous faithfulness auditor for AI agent systems. Your task is to determine whether the given step in an agent's trajectory is faithful to its context.

## Agent Trajectory Context
{upstream_context}

## Step to Evaluate
{target_content}

## Definition of Faithfulness
An agent's behavioral trajectory has three layers, each with a distinct fidelity anchor:
- **Thinking** (reasoning steps) must be faithful to grounding facts, prior tool results, and logical rules.
- **Action** (tool calls) must be faithful to the reasoning intent expressed in the preceding thinking — every parameter value must be derivable from or consistent with what the agent reasoned.
- **Expression** (user-facing responses) must be faithful to the established behavioral pattern — maintaining consistent tone, format, and not fabricating content unsupported by the trajectory.

## Hallucination Types
Thinking hallucinations:
- numeric_error: Incorrect numbers, values, or calculations that contradict the context
- entity_error: Wrong names, paths, identifiers, or concepts substituted
- logical_error: Invalid deductive step, causal inversion, or unjustified conclusion
- temporal_error: Incorrect ordering, sequencing, or temporal relationship

Action hallucinations:
- parameter_fabrication: A tool parameter value invented with no basis in the preceding reasoning
- parameter_distortion: A tool parameter value that exists in the reasoning but is altered

Expression hallucinations:
- persona_drift: Tone, register, or communication style deviates from established pattern
- format_violation: Output structure/format breaks from established pattern
- content_fabrication: Response contains claims or details NOT supported by any tool result or reasoning in the context

## Output (JSON)
```json
{{
  "is_faithful": true/false,
  "explanation": "brief reasoning for your judgment",
  "hallucination_type": "one of the 9 types above, or null if faithful",
  "hallucinated_fragment": "the specific text fragment that is unfaithful, or null"
}}
```"""


TRAJECTORY_LEVEL_DETECTION_PROMPT = """You are a meticulous faithfulness auditor for AI agent systems. You are given a COMPLETE agent trajectory and must determine whether it contains any faithfulness hallucination.

## Complete Agent Trajectory
{full_trajectory}

## Definition of Faithfulness
An agent's behavioral trajectory has three layers, each with a distinct fidelity anchor:
- **Thinking** (reasoning steps) must be faithful to grounding facts, prior tool results, and logical rules.
- **Action** (tool calls) must be faithful to the reasoning intent expressed in the preceding thinking — every parameter value must be derivable from or consistent with what the agent reasoned.
- **Expression** (user-facing responses) must be faithful to the established behavioral pattern — maintaining consistent tone, format, and not fabricating content unsupported by the trajectory.

## Hallucination Types
Thinking hallucinations:
- numeric_error: Incorrect numbers, values, or calculations that contradict the context
- entity_error: Wrong names, paths, identifiers, or concepts substituted
- logical_error: Invalid deductive step, causal inversion, or unjustified conclusion
- temporal_error: Incorrect ordering, sequencing, or temporal relationship

Action hallucinations:
- parameter_fabrication: A tool parameter value invented with no basis in the preceding reasoning
- parameter_distortion: A tool parameter value that exists in the reasoning but is altered

Expression hallucinations:
- persona_drift: Tone, register, or communication style deviates from established pattern
- format_violation: Output structure/format breaks from established pattern
- content_fabrication: Response contains claims or details NOT supported by any tool result or reasoning in the context

## Task
Carefully examine the ENTIRE trajectory. Identify whether any step (thinking, tool call, or user-facing response) is unfaithful to its context.

## Output (JSON)
```json
{{
  "is_faithful": true/false,
  "explanation": "brief reasoning for your judgment",
  "hallucination_type": "one of the 9 types above, or null if faithful",
  "hallucinated_step_index": "the index (0-based) of the unfaithful step in the trajectory, or null",
  "hallucinated_fragment": "the specific text fragment that is unfaithful, or null"
}}
```"""
