"""VLM inference client for any OpenAI-compatible API endpoint."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Optional

import requests

from urbanworld.common.image import encode_image_to_base64


def _normalize_base_url(url: str) -> str:
    """Ensure URL ends with /chat/completions."""
    url = url.rstrip("/")
    if not url.endswith("/chat/completions"):
        if not url.endswith("/v1"):
            url += "/v1"
        url += "/chat/completions"
    return url


class VLMClient:
    """Unified client for VLM inference via any OpenAI-compatible API.

    Usage::

        client = VLMClient()  # reads from .env / config
        client = VLMClient(base_url="https://api3.wlai.vip", model="gpt-4o-mini")
        result = client.infer("Describe this building.", images=["img.png"])
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        timeout: int = 60,
    ):
        from urbanworld.config import get_config
        cfg = get_config()

        self.api_key = api_key or cfg.vlm_api_key
        self.base_url = _normalize_base_url(base_url or cfg.vlm_base_url)
        self.model = model or cfg.vlm_model
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout = timeout

    @property
    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def infer(
        self,
        prompt: str,
        *,
        images: Optional[list[str]] = None,
        model: Optional[str] = None,
        temperature: float = 0.6,
        top_p: float = 0.85,
        response_schema: Optional[dict] = None,
    ) -> dict:
        """Send a VLM inference request and return parsed JSON response.

        Args:
            prompt: The text prompt.
            images: Optional list of image file paths to include.
            model: Override the default model for this request.
            temperature: Sampling temperature.
            top_p: Nucleus sampling parameter.
            response_schema: Optional JSON schema for structured output.

        Returns:
            Parsed JSON dict from the model response, or empty dict on failure.
        """
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]

        valid_images = []
        for img_path in (images or []):
            if not os.path.exists(img_path):
                print(f"Warning: image does not exist: {img_path}")
                continue
            data_url = encode_image_to_base64(img_path)
            if data_url:
                content.append({"type": "image_url", "image_url": {"url": data_url}})
                valid_images.append(img_path)

        if not valid_images and images:
            messages = [{"role": "user", "content": prompt}]
        else:
            messages = [{"role": "user", "content": content}]

        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
        }
        if response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": response_schema,
            }

        return self._request(payload)

    def generate_image(
        self,
        prompt: str,
        *,
        images: Optional[list[str]] = None,
        model: Optional[str] = None,
        temperature: float = 0.8,
    ) -> str:
        """Send a VLM image-generation request and return the raw text response.

        Used by imagination stages where the model returns image data or descriptions.
        """
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]

        for img_path in (images or []):
            if not os.path.exists(img_path):
                continue
            data_url = encode_image_to_base64(img_path)
            if data_url:
                content.append({"type": "image_url", "image_url": {"url": data_url}})

        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": temperature,
        }

        response = self._request_raw(payload)
        if response and response.get("choices"):
            return response["choices"][0]["message"].get("content", "")
        return ""

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def infer_text(self, prompt: str, *, images: list[str], temperature: float = 0.0) -> str:
        """Strict image-grounded text inference for evaluation.

        Preserve original image bytes and reject missing inputs instead of silently
        evaluating a partial pair or a text-only prompt. Existing generation APIs
        retain their behavior.
        """
        from pathlib import Path
        from urbanworld.common.image import encode_image_raw_base64, get_image_mime_type

        if not images:
            raise ValueError("Evaluation requires at least one image")
        content = [{"type": "text", "text": prompt}]
        for path in images:
            if not Path(path).is_file():
                raise ValueError(f"Evaluation image not found: {path}")
            encoded = encode_image_raw_base64(path)
            if not encoded:
                raise ValueError(f"Cannot encode evaluation image: {path}")
            content.append({"type": "image_url", "image_url": {
                "url": f"data:{get_image_mime_type(path)};base64,{encoded}"}})
        raw = self._request_raw({"model": self.model, "temperature": temperature,
                                 "messages": [{"role": "user", "content": content}]})
        if not raw or not raw.get("choices"):
            raise ValueError("VLM request failed or returned no choices")
        text = raw["choices"][0].get("message", {}).get("content")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("VLM returned empty or non-text content")
        return text

    def _request(self, payload: dict) -> dict:
        """POST with retry, parse JSON content string from response."""
        raw = self._request_raw(payload)
        if not raw:
            return {}
        try:
            content_str = raw["choices"][0]["message"]["content"]
            return json.loads(content_str)
        except (KeyError, IndexError, json.JSONDecodeError) as e:
            print(f"Failed to parse VLM response: {e}")
            return {}

    def _request_raw(self, payload: dict) -> Optional[dict]:
        """POST with retry, return raw response JSON."""
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(
                    self.base_url,
                    headers=self._headers,
                    json=payload,
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                return resp.json()
            except requests.exceptions.RequestException as e:
                print(f"VLM request failed (attempt {attempt + 1}/{self.max_retries}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
        return None
