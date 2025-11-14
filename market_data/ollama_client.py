"""Ollama API Client for Phi-4 4-bit Model Integration.

This module provides a clean interface to interact with Ollama's API
for running Phi-4 4-bit model with long context support on CPU.
"""

import json
import logging
from typing import Dict, List, Optional, Union, Generator
import requests
from dataclasses import dataclass


logger = logging.getLogger(__name__)


@dataclass
class OllamaConfig:
    """Configuration for Ollama API client."""

    base_url: str = "http://localhost:11434"
    model: str = "phi4:4bit"  # Phi-4 4-bit quantized model
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    num_ctx: int = 128000  # Phi-4 supports long context (128k tokens)
    repeat_penalty: float = 1.1
    timeout: int = 300  # 5 minutes timeout for long context processing
    stream: bool = False


class OllamaClient:
    """Client for interacting with Ollama API."""

    def __init__(self, config: Optional[OllamaConfig] = None):
        """Initialize Ollama client.

        Args:
            config: Optional configuration object. If None, uses defaults.
        """
        self.config = config or OllamaConfig()
        self._session = requests.Session()
        logger.info(f"Initialized Ollama client for model: {self.config.model}")

    def _build_request_payload(
        self,
        prompt: str,
        system: Optional[str] = None,
        **kwargs
    ) -> Dict:
        """Build the API request payload.

        Args:
            prompt: The user prompt to send to the model.
            system: Optional system prompt for context.
            **kwargs: Additional parameters to override config defaults.

        Returns:
            Dictionary containing the request payload.
        """
        payload = {
            "model": kwargs.get("model", self.config.model),
            "prompt": prompt,
            "stream": kwargs.get("stream", self.config.stream),
            "options": {
                "temperature": kwargs.get("temperature", self.config.temperature),
                "top_p": kwargs.get("top_p", self.config.top_p),
                "top_k": kwargs.get("top_k", self.config.top_k),
                "num_ctx": kwargs.get("num_ctx", self.config.num_ctx),
                "repeat_penalty": kwargs.get("repeat_penalty", self.config.repeat_penalty),
            }
        }

        if system:
            payload["system"] = system

        return payload

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        **kwargs
    ) -> str:
        """Generate a completion from the Phi-4 model.

        Args:
            prompt: The user prompt to send to the model.
            system: Optional system prompt for context.
            **kwargs: Additional parameters to override config defaults.

        Returns:
            The generated text completion.

        Raises:
            requests.RequestException: If the API request fails.
        """
        url = f"{self.config.base_url}/api/generate"
        payload = self._build_request_payload(prompt, system, **kwargs)

        try:
            response = self._session.post(
                url,
                json=payload,
                timeout=kwargs.get("timeout", self.config.timeout)
            )
            response.raise_for_status()

            result = response.json()
            return result.get("response", "")

        except requests.RequestException as e:
            logger.error(f"Error calling Ollama API: {e}")
            raise

    def generate_stream(
        self,
        prompt: str,
        system: Optional[str] = None,
        **kwargs
    ) -> Generator[str, None, None]:
        """Generate a streaming completion from the Phi-4 model.

        Args:
            prompt: The user prompt to send to the model.
            system: Optional system prompt for context.
            **kwargs: Additional parameters to override config defaults.

        Yields:
            Chunks of generated text as they arrive.

        Raises:
            requests.RequestException: If the API request fails.
        """
        url = f"{self.config.base_url}/api/generate"
        payload = self._build_request_payload(prompt, system, stream=True, **kwargs)

        try:
            response = self._session.post(
                url,
                json=payload,
                stream=True,
                timeout=kwargs.get("timeout", self.config.timeout)
            )
            response.raise_for_status()

            for line in response.iter_lines():
                if line:
                    chunk = json.loads(line)
                    if "response" in chunk:
                        yield chunk["response"]
                    if chunk.get("done", False):
                        break

        except requests.RequestException as e:
            logger.error(f"Error calling Ollama API (streaming): {e}")
            raise

    def chat(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> str:
        """Chat completion using conversation history.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.
            **kwargs: Additional parameters to override config defaults.

        Returns:
            The assistant's response.

        Raises:
            requests.RequestException: If the API request fails.
        """
        url = f"{self.config.base_url}/api/chat"

        payload = {
            "model": kwargs.get("model", self.config.model),
            "messages": messages,
            "stream": kwargs.get("stream", self.config.stream),
            "options": {
                "temperature": kwargs.get("temperature", self.config.temperature),
                "top_p": kwargs.get("top_p", self.config.top_p),
                "top_k": kwargs.get("top_k", self.config.top_k),
                "num_ctx": kwargs.get("num_ctx", self.config.num_ctx),
                "repeat_penalty": kwargs.get("repeat_penalty", self.config.repeat_penalty),
            }
        }

        try:
            response = self._session.post(
                url,
                json=payload,
                timeout=kwargs.get("timeout", self.config.timeout)
            )
            response.raise_for_status()

            result = response.json()
            return result.get("message", {}).get("content", "")

        except requests.RequestException as e:
            logger.error(f"Error calling Ollama chat API: {e}")
            raise

    def list_models(self) -> List[Dict]:
        """List available models in Ollama.

        Returns:
            List of model information dictionaries.

        Raises:
            requests.RequestException: If the API request fails.
        """
        url = f"{self.config.base_url}/api/tags"

        try:
            response = self._session.get(url)
            response.raise_for_status()

            result = response.json()
            return result.get("models", [])

        except requests.RequestException as e:
            logger.error(f"Error listing Ollama models: {e}")
            raise

    def pull_model(self, model_name: Optional[str] = None) -> bool:
        """Pull/download a model to Ollama.

        Args:
            model_name: Name of the model to pull. If None, uses config model.

        Returns:
            True if successful, False otherwise.
        """
        model = model_name or self.config.model
        url = f"{self.config.base_url}/api/pull"

        try:
            response = self._session.post(
                url,
                json={"name": model},
                stream=True,
                timeout=600  # 10 minutes for model download
            )
            response.raise_for_status()

            for line in response.iter_lines():
                if line:
                    status = json.loads(line)
                    logger.info(f"Pull status: {status.get('status', '')}")

            return True

        except requests.RequestException as e:
            logger.error(f"Error pulling model {model}: {e}")
            return False

    def check_health(self) -> bool:
        """Check if Ollama server is running and accessible.

        Returns:
            True if server is healthy, False otherwise.
        """
        try:
            response = self._session.get(
                f"{self.config.base_url}/api/tags",
                timeout=5
            )
            return response.status_code == 200
        except requests.RequestException:
            return False


def main():
    """Example usage of OllamaClient."""
    import sys

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # Initialize client
    client = OllamaClient()

    # Check health
    if not client.check_health():
        logger.error("Ollama server is not running. Please start it with: ollama serve")
        sys.exit(1)

    # List available models
    models = client.list_models()
    logger.info(f"Available models: {[m['name'] for m in models]}")

    # Check if phi4:4bit is available
    phi4_available = any("phi4" in m["name"] for m in models)
    if not phi4_available:
        logger.info("Phi-4 4-bit model not found. Attempting to pull...")
        client.pull_model("phi4:4bit")

    # Example: Generate market analysis
    prompt = """Analyze the following market indicators and provide insights:

    - US Treasury 2Y yield: 4.50%
    - US Treasury 10Y yield: 4.25%
    - 2Y-10Y spread: -0.25% (inverted)
    - DXY (Dollar Index): 103.5
    - Gold (XAU/USD): $2,050
    - S&P 500 futures (ES): 4,500

    What does this suggest about market conditions?"""

    system_prompt = "You are a financial market analyst with expertise in bonds, currencies, and equities."

    logger.info("Generating market analysis...")
    response = client.generate(prompt, system=system_prompt)
    print("\n" + "="*80)
    print("MARKET ANALYSIS")
    print("="*80)
    print(response)
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
