# AgentFaithBench

**Detecting Faithfulness Hallucinations in What Agents Think, Do, and Say**

AgentFaithBench is a benchmark for multi-dimensional faithfulness auditing of LLM-based agentic systems. It decomposes agent faithfulness into three auditable dimensions — **Thinking**, **Action**, and **Expression** — each anchored to an explicit fidelity contract.

## Key Features

- **9 hallucination sub-types** across 3 dimensions (Think-Act-Express taxonomy)
- **321 high-quality counterfactual pairs** with controlled injection
- **Two evaluation settings**: Online (step-level) and Offline (trajectory-level) auditing
- **Anchor-Ground Editor-Critic framework** for benchmark construction
- **5 frontier LLMs evaluated**: Gemini-3.1-Pro, Kimi-K2.5, Qwen3-Max, GPT-5.1, DeepSeek-V3.2

## Repository Structure

```
AgentFaithBench/
├── README.md
├── src/                          # Source code
│   ├── injection/                # Hallucination injection pipeline
│   │   ├── base.py              # Base injector class
│   │   ├── thinking_injector.py # Thinking dimension injector
│   │   ├── action_injector.py   # Action dimension injector
│   │   └── expression_injector.py # Expression dimension injector
│   ├── detection/                # Detection evaluation
│   │   ├── detector.py          # LLM-based detector
│   │   └── evaluator.py         # Metrics computation (FD-Acc, FDG, DBI, Step-Loc, Ident.F1)
│   ├── trajectory_parser.py     # Trajectory parsing utilities
│   ├── llm_client.py            # LLM API client (configure your own endpoint)
│   └── utils.py                 # Shared utilities
├── config/                       # Configuration
│   ├── settings.py              # Project settings (set API keys via environment variables)
│   └── prompts/                 # All prompts used in the paper
│       ├── injection/           # Editor prompts for each dimension
│       ├── critic/              # Critic prompts for quality verification
│       └── detection/           # Detection prompts (unified across dimensions)
├── scripts/                      # Entry point scripts
│   ├── run_injection.py         # Run the injection pipeline
│   └── run_detection.py         # Run detection experiments
└── data/
    ├── processed/
    │   └── filtered_trajectories/  # 67 filtered seed trajectories
    └── output/
        ├── injected/             # 321 counterfactual pairs
        │   ├── thinking.jsonl    # 135 Thinking hallucination pairs
        │   ├── action.jsonl      # 66 Action hallucination pairs
        │   └── expression.jsonl  # 120 Expression hallucination pairs
        └── detection/            # Detection results (5 models × 3 dims × 2 settings)
```

## Setup

1. Install dependencies:
```bash
pip install requests
```

2. Set environment variables for your LLM API:
```bash
export LLM_API_KEY="your-api-key"
export LLM_API_URL="https://api.openai.com/v1/chat/completions"
```

## Usage

### Run Injection Pipeline
```bash
python scripts/run_injection.py --dimension thinking --output data/output/injected/
```

### Run Detection Evaluation
```bash
python scripts/run_detection.py --model gemini-3.1-pro --setting A --dimension thinking
```

### Evaluate Results
```python
from src.detection.evaluator import evaluate_detection_results
results = evaluate_detection_results("data/output/detection/gemini-3.1-pro_thinking_settingA.jsonl")
print(f"FD-Acc(A): {results['fd_acc_a']:.1%}")
print(f"FDG: {results['fdg']:.3f}")
```

## Benchmark Data Format

Each entry in the injected JSONL files contains:
```json
{
  "trajectory_id": "...",
  "step_index": 5,
  "dimension": "thinking",
  "sub_type": "entity_error",
  "gold_content": "original faithful step content",
  "hallu_content": "modified hallucinated step content",
  "original_fragment": "exact text that was changed",
  "hallucinated_fragment": "replacement text",
  "quality_score": 8.5,
  "context": "full trajectory context for detection"
}
```

## Metrics

- **FD-Acc(G/H/A)**: Faithfulness Detection Accuracy (Gold/Hallucinated/Average)
- **Ident. F1**: Sub-type identification macro-F1
- **Step-Loc**: Step-index localization accuracy (Setting B only)
- **FDG**: Faithfulness Discrimination Gap = FD-Acc(G) + FD-Acc(H) - 1
- **DBI**: Detection Bias Index = FD-Acc(G) - FD-Acc(H)

## Citation

If you use AgentFaithBench in your research, please cite:

```bibtex
@inproceedings{chen2027agentfaithbench,
  title={AgentFaithBench: Detecting Faithfulness Hallucinations in What Agents Think, Do, and Say},
  author={Chen, Shisong and Yang, Wenyan and Zhu, Qian and Qi, Licai and Yang, Kai and Xu, Bo and Xiao, Yanghua},
  booktitle={Proceedings of the IEEE International Conference on Data Engineering (ICDE)},
  year={2027}
}
```

## License

This benchmark is released for research purposes. The seed trajectories are derived from the [pi-mono](https://huggingface.co/datasets/badlogicgames/pi-mono) dataset.
