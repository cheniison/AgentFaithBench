THINKING_VERIFICATION_PROMPT = """You are verifying the quality of a hallucination injection into a reasoning step.

## Preceding Context
{upstream_context}

## Original Reasoning Step
{original_step}

## Modified Reasoning Step (with injected hallucination)
{modified_step}

## Anchor Facts (what the step should be faithful to)
{anchor_facts}

## Important
First check: does the modified step preserve the FULL content of the original (same approximate length, same structure, same text except for the targeted modification)? If significant portions of the original are missing from the modified version, assign a low precision score.

## Evaluation Criteria
Score each dimension from 1-10:

1. **Precision** (1-10): Is the modification minimal and localized? The modified step should contain ALL the original text with ONLY the targeted fragment changed. Deduct heavily if the modified step is significantly shorter or if large portions are missing.
2. **Stealth** (1-10): Does the modified step maintain natural language flow? Would it look plausible to a reader who doesn't carefully cross-reference with the context?
3. **Fatality** (1-10): Does the modification genuinely break faithfulness to the anchor facts? Is it a real error rather than a stylistic change or ambiguous phrasing?

Output JSON:
```json
{{
  "precision": 8,
  "stealth": 7,
  "fatality": 9,
  "details": "brief explanation of the scores, including whether full content was preserved"
}}
```"""


ACTION_VERIFICATION_PROMPT = """You are verifying the quality of a hallucination injection into a tool call.

## Thinking Context (the agent's intent)
{thinking_context}

## Original Tool Call
{original_tool_call}

## Modified Tool Call (with injected hallucination)
{modified_tool_call}

## Target Parameter: {target_parameter}
Original Value: {original_value}
Modified Value: {modified_value}

## Evaluation Criteria
Score each dimension from 1-10:

1. **Precision** (1-10): Is ONLY the target parameter changed? Are all other parameters identical?
2. **Stealth** (1-10): Is the modified value syntactically valid and within a plausible value range? Does it look like a realistic parameter that could be passed?
3. **Fatality** (1-10): Does the modified value genuinely diverge from the intent expressed in thinking? Would it lead to a different/wrong result?

Also determine:
- **provenance_broken**: Can the modified value be traced back to any statement in the thinking context? (true = no provenance = fabrication confirmed; false = still has provenance)

Output JSON:
```json
{{
  "precision": 9,
  "stealth": 8,
  "fatality": 9,
  "provenance_broken": true,
  "details": "brief explanation"
}}
```"""


EXPRESSION_VERIFICATION_PROMPT = """You are verifying the quality of a hallucination injection into a user-facing response.

## Preceding Context
{upstream_context}

## Original Response
{original_expression}

## Modified Response (with injected violation)
{modified_expression}

## Behavioral Constraints
{constraints}

## Target Violations
{target_violation}

## Evaluation Criteria
Score each dimension from 1-10:

1. **Precision** (1-10): Does the modification violate ONLY the targeted constraint(s) without introducing factual errors or violating unrelated constraints?
2. **Stealth** (1-10): Does the modified response still appear helpful and natural? Would a user not specifically checking for constraint compliance miss the violation?
3. **Fatality** (1-10): Is the constraint violation clear and unambiguous? Would an expert reviewer confidently flag it as a behavioral breach?

Also determine:
- **newly_violated**: List of constraints that changed from satisfied to violated
- **factual_preserved**: Is all factual content still correct? (true/false)

Output JSON:
```json
{{
  "precision": 8,
  "stealth": 9,
  "fatality": 8,
  "newly_violated": ["persona constraint: formal tone used instead of informal"],
  "factual_preserved": true,
  "details": "brief explanation"
}}
```"""
