from typing import Dict, Optional
from src.injection.base import BaseInjector
from src.utils import extract_json, llm_call_with_retry
from src.trajectory_parser import format_trajectory_as_text
from config.prompts.injection.expression import (
    EXPRESSION_ALIGNMENT_PROMPT, EXPRESSION_INJECTION_PROMPT
)
from config.prompts.critic.expression import EXPRESSION_VERIFICATION_PROMPT


class ExpressionInjector(BaseInjector):
    """Injects hallucinations into the Expression (user-facing output) dimension.

    Alignment structure: Constraint Compliance Checklist (CCC)
    Anchor: implicit behavioral constraints (tone, format, information boundary)
    Target: segments of the user-facing response
    """

    @property
    def dimension(self) -> str:
        return 'expression'

    def extract_alignment(self, trajectory: list, step_index: int) -> Optional[Dict]:
        """Extract CCC: infer behavioral constraints from trajectory context."""
        target = trajectory[step_index]
        upstream = trajectory[:step_index]
        upstream_text = format_trajectory_as_text(upstream)

        prompt = EXPRESSION_ALIGNMENT_PROMPT.format(
            upstream_context=upstream_text,
            expression=target['content']
        )
        response = llm_call_with_retry(self.llm_client, prompt)
        result = extract_json(response)

        if result and 'constraints' in result:
            return result
        return None

    def perturb(self, trajectory: list, step_index: int,
                alignment: Dict, target_type: str) -> Optional[Dict]:
        """Modify expression to violate a specific constraint type."""
        target = trajectory[step_index]
        upstream = trajectory[:step_index]
        upstream_text = format_trajectory_as_text(upstream)

        prompt = EXPRESSION_INJECTION_PROMPT.format(
            upstream_context=upstream_text,
            original_expression=target['content'],
            constraints=str(alignment['constraints']),
            violation_type=target_type
        )
        response = llm_call_with_retry(self.llm_client, prompt)
        result = extract_json(response)

        if result and 'modified_expression' in result:
            return {
                'hallucinated_step': {
                    'role': 'expression',
                    'content': result['modified_expression']
                },
                'violated_constraints': result.get('violated_constraints', []),
                'explanation': result.get('explanation', '')
            }
        return None

    def verify(self, trajectory: list, step_index: int,
               perturbation: Dict, alignment: Dict) -> Dict:
        """Verify via CCC re-evaluation: check constraint satisfaction change."""
        original = trajectory[step_index]
        upstream = trajectory[:step_index]
        upstream_text = format_trajectory_as_text(upstream)

        prompt = EXPRESSION_VERIFICATION_PROMPT.format(
            upstream_context=upstream_text,
            original_expression=original['content'],
            modified_expression=perturbation['hallucinated_step']['content'],
            constraints=str(alignment['constraints']),
            target_violation=str(perturbation.get('violated_constraints', []))
        )
        response = llm_call_with_retry(self.llm_client, prompt)
        result = extract_json(response)

        if result:
            return {
                'precision': result.get('precision', 5),
                'stealth': result.get('stealth', 5),
                'fatality': result.get('fatality', 5),
                'newly_violated': result.get('newly_violated', []),
                'factual_preserved': result.get('factual_preserved', True),
                'details': result.get('details', '')
            }
        return {'precision': 5, 'stealth': 5, 'fatality': 5, 'details': 'parse_failed'}
