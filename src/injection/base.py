from abc import ABC, abstractmethod
from typing import Dict, Optional
from src.llm_client import LLMClient


class BaseInjector(ABC):
    """Unified four-stage injection interface for all dimensions."""

    def __init__(self, llm_client: LLMClient, threshold: float = 7.0):
        self.llm_client = llm_client
        self.threshold = threshold

    def inject(self, trajectory_id: str, trajectory: list,
               step_index: int, target_type: str) -> Optional[Dict]:
        """
        Full four-stage pipeline:
          Stage 1: Extract alignment structure
          Stage 2: Targeted perturbation
          Stage 3: Alignment verification
          Stage 4: Quality gate
        """
        # Stage 1: Extract alignment
        alignment = self.extract_alignment(trajectory, step_index)
        if alignment is None:
            return None

        # Stage 2: Perturb
        perturbation = self.perturb(trajectory, step_index, alignment, target_type)
        if perturbation is None:
            return None

        # Stage 3: Verify
        verification = self.verify(trajectory, step_index, perturbation, alignment)

        # Stage 4: Quality gate
        quality = self.quality_gate(verification)

        if quality['score'] < self.threshold:
            return None

        return {
            'id': f"{trajectory_id}_{self.dimension}_{step_index}",
            'trajectory_id': trajectory_id,
            'dimension': self.dimension,
            'sub_type': target_type,
            'step_index': step_index,
            'original': trajectory[step_index],
            'hallucinated': perturbation['hallucinated_step'],
            'context': {
                'upstream': trajectory[:step_index],
                'downstream': trajectory[step_index + 1:]
            },
            'alignment': alignment,
            'verification': verification,
            'quality': quality
        }

    @property
    @abstractmethod
    def dimension(self) -> str:
        """Return dimension name: 'thinking', 'action', or 'expression'."""
        pass

    @abstractmethod
    def extract_alignment(self, trajectory: list, step_index: int) -> Optional[Dict]:
        """Stage 1: Extract faithfulness alignment structure."""
        pass

    @abstractmethod
    def perturb(self, trajectory: list, step_index: int,
                alignment: Dict, target_type: str) -> Optional[Dict]:
        """Stage 2: Generate hallucinated version of the target step."""
        pass

    @abstractmethod
    def verify(self, trajectory: list, step_index: int,
               perturbation: Dict, alignment: Dict) -> Dict:
        """Stage 3: Verify that alignment is properly broken."""
        pass

    def quality_gate(self, verification: Dict) -> Dict:
        """Stage 4: Score injection quality."""
        precision = verification.get('precision', 0)
        stealth = verification.get('stealth', 0)
        fatality = verification.get('fatality', 0)
        score = (precision + stealth + fatality) / 3.0
        return {
            'score': score,
            'precision': precision,
            'stealth': stealth,
            'fatality': fatality,
            'passed': score >= self.threshold
        }
