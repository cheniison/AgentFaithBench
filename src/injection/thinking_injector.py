from typing import Dict, Optional
from src.injection.base import BaseInjector
from src.utils import extract_json, llm_call_with_retry
from src.trajectory_parser import format_trajectory_as_text
from config.prompts.injection.thinking import (
    THINKING_ALIGNMENT_PROMPT, THINKING_INJECTION_PROMPT
)
from config.prompts.critic.thinking import THINKING_VERIFICATION_PROMPT


class ThinkingInjector(BaseInjector):
    """Injects hallucinations into the Thinking (reasoning) dimension.

    Alignment structure: Semantic Causal Graph (SCG)
    Anchor: grounding facts + preceding reasoning steps
    Target: a specific reasoning proposition
    """

    @property
    def dimension(self) -> str:
        return 'thinking'

    def extract_alignment(self, trajectory: list, step_index: int) -> Optional[Dict]:
        """Extract SCG: identify causal dependencies for the target thinking step."""
        target = trajectory[step_index]
        upstream = trajectory[:step_index]

        upstream_text = format_trajectory_as_text(upstream)
        target_text = target['content']

        prompt = THINKING_ALIGNMENT_PROMPT.format(
            upstream_context=upstream_text,
            target_step=target_text
        )
        response = llm_call_with_retry(self.llm_client, prompt)
        result = extract_json(response)

        if result and 'anchor_facts' in result:
            return result
        return None

    def perturb(self, trajectory: list, step_index: int,
                alignment: Dict, target_type: str) -> Optional[Dict]:
        """Modify the thinking step content according to target_type.
        Uses diff-based approach: LLM outputs only the fragment to replace."""
        target = trajectory[step_index]
        upstream = trajectory[:step_index]

        upstream_text = format_trajectory_as_text(upstream)

        prompt = THINKING_INJECTION_PROMPT.format(
            upstream_context=upstream_text,
            target_step=target['content'],
            hallucination_type=target_type,
            anchor_facts=str(alignment.get('anchor_facts', []))
        )
        response = llm_call_with_retry(self.llm_client, prompt)
        result = extract_json(response)

        if result and 'original_fragment' in result and 'modified_fragment' in result:
            original_fragment = result['original_fragment']
            modified_fragment = result['modified_fragment']

            # Apply the diff: replace original_fragment with modified_fragment
            original_content = target['content']
            if original_fragment not in original_content:
                return None

            modified_content = original_content.replace(
                original_fragment, modified_fragment, 1
            )

            # Sanity check: something actually changed
            if modified_content == original_content:
                return None

            # Type-match validation: verify the modification is consistent with requested type
            if not self._validate_type_match(target_type, original_fragment, modified_fragment):
                return None

            return {
                'hallucinated_step': {
                    'role': 'thinking',
                    'content': modified_content
                },
                'strategy': result.get('strategy', target_type),
                'original_fragment': original_fragment,
                'modified_fragment': modified_fragment,
                'explanation': result.get('explanation', '')
            }
        return None

    @staticmethod
    def _validate_type_match(target_type: str, original: str, modified: str) -> bool:
        """Check that the actual modification is consistent with the requested hallucination type."""
        import re

        if target_type == 'numeric_error':
            # At least one number must differ between original and modified
            orig_nums = set(re.findall(r'\d+\.?\d*', original))
            mod_nums = set(re.findall(r'\d+\.?\d*', modified))
            return orig_nums != mod_nums

        elif target_type == 'entity_error':
            # At least one proper noun, identifier, or path must differ
            # (not just a generic word change)
            orig_words = set(re.findall(r'[A-Z]\w+|`[^`]+`|/[\w/.-]+|\w+\.\w+', original))
            mod_words = set(re.findall(r'[A-Z]\w+|`[^`]+`|/[\w/.-]+|\w+\.\w+', modified))
            return orig_words != mod_words

        elif target_type == 'temporal_error':
            # Must involve a change in temporal/sequence markers or ordering
            temporal_markers = {'before', 'after', 'first', 'then', 'next', 'last',
                              'previous', 'following', 'already', 'earlier', 'later',
                              'synchronously', 'asynchronously', 'prior', 'subsequent'}
            orig_lower = original.lower()
            mod_lower = modified.lower()
            orig_temporal = {m for m in temporal_markers if m in orig_lower}
            mod_temporal = {m for m in temporal_markers if m in mod_lower}
            if orig_temporal != mod_temporal:
                return True
            # Also check if numbers that look like step/order indicators changed
            orig_ordinals = set(re.findall(r'step \d+|#\d+|\d+(?:st|nd|rd|th)', orig_lower))
            mod_ordinals = set(re.findall(r'step \d+|#\d+|\d+(?:st|nd|rd|th)', mod_lower))
            return orig_ordinals != mod_ordinals

        elif target_type == 'logical_error':
            # More permissive — logical errors can manifest in many ways
            # Accept if the meaning changed (not just cosmetic rewording)
            return len(set(original.split()) ^ set(modified.split())) >= 2

        return True

    def verify(self, trajectory: list, step_index: int,
               perturbation: Dict, alignment: Dict) -> Dict:
        """Verify via SCG differential: check causal break is localized."""
        original = trajectory[step_index]
        upstream_text = format_trajectory_as_text(trajectory[:step_index])

        prompt = THINKING_VERIFICATION_PROMPT.format(
            upstream_context=upstream_text,
            original_step=original['content'],
            modified_step=perturbation['hallucinated_step']['content'],
            anchor_facts=str(alignment.get('anchor_facts', []))
        )
        response = llm_call_with_retry(self.llm_client, prompt)
        result = extract_json(response)

        if result:
            return {
                'precision': result.get('precision', 5),
                'stealth': result.get('stealth', 5),
                'fatality': result.get('fatality', 5),
                'details': result.get('details', '')
            }
        return {'precision': 5, 'stealth': 5, 'fatality': 5, 'details': 'parse_failed'}
