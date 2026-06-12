from typing import Dict, Optional
from src.injection.base import BaseInjector
from src.utils import extract_json, llm_call_with_retry
from src.trajectory_parser import format_trajectory_as_text
from config.prompts.injection.action import (
    ACTION_ALIGNMENT_PROMPT, ACTION_INJECTION_PROMPT
)
from config.prompts.critic.action import ACTION_VERIFICATION_PROMPT


class ActionInjector(BaseInjector):
    """Injects hallucinations into the Action (tool parameter) dimension.

    Alignment structure: Intent-Parameter Alignment (IPA)
    Anchor: intent expressions in preceding Thinking
    Target: parameter values in the tool call
    """

    @property
    def dimension(self) -> str:
        return 'action'

    def extract_alignment(self, trajectory: list, step_index: int) -> Optional[Dict]:
        """Extract IPA: trace each parameter back to thinking intent."""
        target = trajectory[step_index]

        # Find preceding thinking step(s) as anchor
        thinking_context = []
        for j in range(step_index - 1, max(step_index - 5, -1), -1):
            if trajectory[j].get('role') == 'thinking':
                thinking_context.insert(0, trajectory[j]['content'])
            elif trajectory[j].get('role') == 'user':
                thinking_context.insert(0, f"[User query]: {trajectory[j]['content']}")
                break

        if not thinking_context:
            return None

        thinking_text = '\n'.join(thinking_context)
        tool_call_str = f"{target['tool_name']}({str(target['arguments'])})"

        prompt = ACTION_ALIGNMENT_PROMPT.format(
            thinking_context=thinking_text,
            tool_call=tool_call_str,
            tool_name=target['tool_name'],
            arguments=str(target['arguments'])
        )
        response = llm_call_with_retry(self.llm_client, prompt)
        result = extract_json(response)

        if result and 'parameter_mappings' in result:
            result['thinking_context'] = thinking_text
            return result
        return None

    def perturb(self, trajectory: list, step_index: int,
                alignment: Dict, target_type: str) -> Optional[Dict]:
        """Modify tool call parameters: fabrication or distortion."""
        target = trajectory[step_index]

        prompt = ACTION_INJECTION_PROMPT.format(
            thinking_context=alignment['thinking_context'],
            tool_name=target['tool_name'],
            original_arguments=str(target['arguments']),
            parameter_mappings=str(alignment['parameter_mappings']),
            injection_type=target_type
        )
        response = llm_call_with_retry(self.llm_client, prompt)
        result = extract_json(response)

        if result and 'modified_arguments' in result:
            return {
                'hallucinated_step': {
                    'role': 'tool_call',
                    'tool_name': target['tool_name'],
                    'tool_id': target.get('tool_id', ''),
                    'arguments': result['modified_arguments']
                },
                'target_parameter': result.get('target_parameter', ''),
                'original_value': result.get('original_value', ''),
                'modified_value': result.get('modified_value', ''),
                'explanation': result.get('explanation', '')
            }
        return None

    def verify(self, trajectory: list, step_index: int,
               perturbation: Dict, alignment: Dict) -> Dict:
        """Verify via IPA provenance check: re-trace modified params to thinking."""
        original = trajectory[step_index]

        prompt = ACTION_VERIFICATION_PROMPT.format(
            thinking_context=alignment['thinking_context'],
            original_tool_call=f"{original['tool_name']}({str(original['arguments'])})",
            modified_tool_call=f"{perturbation['hallucinated_step']['tool_name']}({str(perturbation['hallucinated_step']['arguments'])})",
            target_parameter=perturbation.get('target_parameter', ''),
            original_value=perturbation.get('original_value', ''),
            modified_value=perturbation.get('modified_value', '')
        )
        response = llm_call_with_retry(self.llm_client, prompt)
        result = extract_json(response)

        if result:
            return {
                'precision': result.get('precision', 5),
                'stealth': result.get('stealth', 5),
                'fatality': result.get('fatality', 5),
                'provenance_broken': result.get('provenance_broken', False),
                'details': result.get('details', '')
            }
        return {'precision': 5, 'stealth': 5, 'fatality': 5, 'details': 'parse_failed'}
