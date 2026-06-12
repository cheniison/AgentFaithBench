import requests
import json
import time
from abc import ABC, abstractmethod


class LLMClient(ABC):
    @abstractmethod
    def generate(self, prompt: str, temperature: float = 0.3) -> str:
        pass


# ==============================================================================
# Platform: Configure your LLM API endpoint
# ==============================================================================

ANTCHAT_API_URL = "https://api.example.com/v1/chat/completions"
ANTCHAT_API_KEY = os.environ.get("LLM_API_KEY", "YOUR_API_KEY_HERE")
ANTCHAT_TIMEOUT = 600


class DeepSeekV32Client(LLMClient):

    def __init__(self, api_url: str = None, api_key: str = None, model: str = None):
        self.api_url = api_url or ANTCHAT_API_URL
        self.api_key = api_key or ANTCHAT_API_KEY
        self.model = model or "DeepSeek-V3.2"
        self.timeout = ANTCHAT_TIMEOUT
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

    def generate(self, prompt: str, temperature: float = 0.3) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "stream": False,
        }
        response = requests.post(
            self.api_url, headers=self.headers,
            json=payload, timeout=self.timeout
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


class KimiK25Client(LLMClient):

    def __init__(self, api_url: str = None, api_key: str = None, model: str = None):
        self.api_url = api_url or ANTCHAT_API_URL
        self.api_key = api_key or ANTCHAT_API_KEY
        self.model = model or "Kimi-K2.5"
        self.timeout = ANTCHAT_TIMEOUT
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

    def generate(self, prompt: str, temperature: float = 0.3) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "stream": False,
        }
        response = requests.post(
            self.api_url, headers=self.headers,
            json=payload, timeout=self.timeout
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


# ==============================================================================
# Platform: Configure your LLM API endpoint (rate limited)
# ==============================================================================

MATRIX_API_URL = "https://api.example.com/v1/chat/completions"
MATRIX_API_KEY = os.environ.get("MATRIX_API_KEY", "YOUR_API_KEY_HERE")
MATRIX_TIMEOUT = 600
MATRIX_REQUEST_INTERVAL = 10.0  # seconds between requests to avoid 429


class _MatrixBaseClient(LLMClient):
    """Base class for matrixllm clients with built-in rate limiting."""
    _last_request_time = 0.0

    def _rate_limit(self):
        elapsed = time.time() - _MatrixBaseClient._last_request_time
        if elapsed < MATRIX_REQUEST_INTERVAL:
            time.sleep(MATRIX_REQUEST_INTERVAL - elapsed)
        _MatrixBaseClient._last_request_time = time.time()


class Gemini31ProClient(_MatrixBaseClient):

    def __init__(self, api_url: str = None, api_key: str = None, model: str = None):
        self.api_url = api_url or MATRIX_API_URL
        self.api_key = api_key or MATRIX_API_KEY
        self.model = model or "gemini-3.1-pro-preview"
        self.timeout = MATRIX_TIMEOUT
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

    def generate(self, prompt: str, temperature: float = 0.3) -> str:
        self._rate_limit()
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "stream": False,
        }
        response = requests.post(
            self.api_url, headers=self.headers,
            json=payload, timeout=self.timeout
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


class Qwen3MaxClient(_MatrixBaseClient):

    def __init__(self, api_url: str = None, api_key: str = None, model: str = None):
        self.api_url = api_url or MATRIX_API_URL
        self.api_key = api_key or MATRIX_API_KEY
        self.model = model or "qwen3-max-preview"
        self.timeout = MATRIX_TIMEOUT
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

    def generate(self, prompt: str, temperature: float = 0.3) -> str:
        self._rate_limit()
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "stream": False,
        }
        response = requests.post(
            self.api_url, headers=self.headers,
            json=payload, timeout=self.timeout
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


class GPT51Client(_MatrixBaseClient):

    def __init__(self, api_url: str = None, api_key: str = None, model: str = None):
        self.api_url = api_url or MATRIX_API_URL
        self.api_key = api_key or MATRIX_API_KEY
        self.model = model or "gpt-5.1-chat"
        self.timeout = MATRIX_TIMEOUT
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

    def generate(self, prompt: str, temperature: float = 0.3) -> str:
        # GPT-5.1 only supports temperature=1.0; ignore the parameter
        self._rate_limit()
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        response = requests.post(
            self.api_url, headers=self.headers,
            json=payload, timeout=self.timeout
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


# ==============================================================================
# Registry
# ==============================================================================

CLIENT_REGISTRY = {
    "deepseek-v3.2": DeepSeekV32Client,
    "kimi-k2.5": KimiK25Client,
    "gemini-3.1-pro": Gemini31ProClient,
    "qwen3-max": Qwen3MaxClient,
    "gpt-5.1": GPT51Client,
}


def get_default_client() -> LLMClient:
    return DeepSeekV32Client()


def get_client(model_name: str) -> LLMClient:
    """Get a client by short model name."""
    model_name = model_name.lower()
    if model_name in CLIENT_REGISTRY:
        return CLIENT_REGISTRY[model_name]()
    raise ValueError(f"Unknown model: {model_name}. Available: {list(CLIENT_REGISTRY.keys())}")


def get_all_clients() -> dict:
    """Get all registered clients for batch evaluation."""
    return {name: cls() for name, cls in CLIENT_REGISTRY.items()}
