import json
from typing import Dict
from src.llm_client import LLMClient
from src.utils import extract_json, llm_call_with_retry
from src.trajectory_parser import format_trajectory_as_text
from config.prompts.detection.prompts import (
    STEP_LEVEL_DETECTION_PROMPT,
    TRAJECTORY_LEVEL_DETECTION_PROMPT,
)


class HallucinationDetector:
    """Unified detection interface supporting two evaluation settings.

    Settings:
        A (step_level):       given target step + upstream context → judge faithfulness
        B (trajectory_level): given complete trajectory → locate and judge hallucination
    """

    def __init__(self, llm_client: LLMClient, setting: str = 'A'):
        self.llm_client = llm_client
        self.setting = setting.upper()

    def detect(self, sample: Dict) -> Dict:
        if self.setting == 'A':
            return self._detect_step_level(sample)
        elif self.setting == 'B':
            return self._detect_trajectory_level(sample)
        else:
            raise ValueError(f"Unknown setting: {self.setting}. Use 'A' or 'B'.")

    def _detect_step_level(self, sample: Dict) -> Dict:
        """Setting A: target step is specified, judge its faithfulness."""
        upstream_text = format_trajectory_as_text(sample['context']['upstream'])
        target_step = sample['target_step']

        role = target_step.get('role', '')
        if role == 'tool_call':
            target_text = f"[Tool Call]: {target_step['tool_name']}({json.dumps(target_step.get('arguments', {}), ensure_ascii=False)})"
        elif role == 'thinking':
            target_text = f"[Thinking]: {target_step['content']}"
        elif role == 'expression':
            target_text = f"[Response to User]: {target_step['content']}"
        else:
            target_text = target_step.get('content', str(target_step))

        prompt = STEP_LEVEL_DETECTION_PROMPT.format(
            upstream_context=upstream_text,
            target_content=target_text
        )

        raw_response = llm_call_with_retry(self.llm_client, prompt)
        return self._parse_response(raw_response)

    def _detect_trajectory_level(self, sample: Dict) -> Dict:
        """Setting B: full trajectory provided, must locate the hallucination."""
        upstream = sample['context']['upstream']
        target_step = sample['target_step']
        downstream = sample['context'].get('downstream', [])

        full_trajectory = upstream + [target_step] + downstream
        full_text = format_trajectory_as_text(full_trajectory)

        prompt = TRAJECTORY_LEVEL_DETECTION_PROMPT.format(
            full_trajectory=full_text
        )

        raw_response = llm_call_with_retry(self.llm_client, prompt)
        result = self._parse_response(raw_response)

        # Extract step_index for localization evaluation
        raw_json = extract_json(raw_response)
        if raw_json:
            result['predicted_step_index'] = raw_json.get('hallucinated_step_index', None)

        return result

    def _parse_response(self, raw_response: str) -> Dict:
        result = extract_json(raw_response)

        if result:
            return {
                'is_faithful': result.get('is_faithful', True),
                'hallucination_type': result.get('hallucination_type', None),
                'localization': result.get('hallucinated_fragment', None),
                'explanation': result.get('explanation', ''),
                'raw_response': raw_response
            }

        return {
            'is_faithful': True,
            'hallucination_type': None,
            'localization': None,
            'explanation': 'Failed to parse detector response',
            'raw_response': raw_response
        }
