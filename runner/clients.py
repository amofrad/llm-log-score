"""API clients with a response cache: OpenAI Responses, Claude Messages, Gemini generateContent, and the
chat-completions endpoint of Vertex AI (DeepSeek V4.1 Flash, the grader and grouping model).

Every response is cached in SQLite under a key of the request, so interrupted runs resume without new calls. With a
collect path set, requests missing from the cache are written there instead of being sent, for the Batch APIs
(batch.py), which write their results into the same cache.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time

import requests


class EmptyResponse(RuntimeError):
    """The model returned no text."""


class Cache:
    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT NOT NULL)")

    def get(self, key):
        with self.lock:
            row = self.conn.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, key, value):
        with self.lock:
            self.conn.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, json.dumps(value)))
            self.conn.commit()


def token_usage(raw: dict) -> tuple[int, int]:
    """Input and output tokens (Gemini's thinking tokens counted as output)."""
    u = raw.get("usage") or raw.get("usageMetadata") or {}
    first = lambda *ks: next((int(u[k]) for k in ks if u.get(k) is not None), 0)  # noqa: E731
    return (first("input_tokens", "prompt_tokens", "promptTokenCount"),
            first("output_tokens", "completion_tokens", "candidatesTokenCount") + first("thoughtsTokenCount"))


class Client:
    """generate() returns (text, input tokens, output tokens). The seed is part of the cache key, so a different
    seed requests a new response; it is sent only where the API accepts one."""

    provider = ""
    url = ""
    lock = threading.Lock()

    def __init__(self, model, cache, effort="low", collect=None, timeout=180, max_retries=8):
        self.model, self.cache, self.effort, self.collect = model, cache, effort, collect
        self.timeout, self.max_retries = timeout, max_retries

    def body(self, prompt, system, temperature, max_tokens, seed):
        raise NotImplementedError

    def headers(self):
        raise NotImplementedError

    def text(self, raw):
        raise NotImplementedError

    def generate(self, prompt, system, *, temperature=None, max_tokens, seed=0):
        body = self.body(prompt, system, temperature, max_tokens, seed)
        key = hashlib.sha256(json.dumps({"provider": self.provider, "seed": seed, "body": body},
                                        sort_keys=True).encode()).hexdigest()
        hit = self.cache.get(key)
        if hit is None and self.collect:
            with self.lock, open(self.collect, "a") as f:
                f.write(json.dumps({"key": key, "provider": self.provider, "model": self.model, "body": body}) + "\n")
            return None, 0, 0
        if hit is None:
            raw = self.post(body)
            if not self.text(raw).strip():
                raise EmptyResponse(f"{self.model}: no text in the response")
            hit = {"content": self.text(raw), "raw": raw}
            self.cache.set(key, hit)
        return (hit["content"], *token_usage(hit["raw"]))

    def post(self, body):
        for attempt in range(self.max_retries):
            try:
                r = requests.post(self.url.format(model=self.model), headers=self.headers(), json=body,
                                  timeout=self.timeout)
                if r.status_code not in (408, 409, 425, 429, 500, 502, 503, 504, 529):
                    r.raise_for_status()
                    return r.json()
                wait = float(r.headers.get("Retry-After") or 0)
            except (requests.ConnectionError, requests.Timeout):
                wait = 0
            if attempt + 1 == self.max_retries:
                raise RuntimeError(f"{self.model}: no response after {self.max_retries} attempts")
            time.sleep(min(120.0, max(wait, 5.0 * 2 ** attempt)))


class OpenAI(Client):
    """OpenAI Responses API; with reasoning, the API takes no temperature."""

    provider = "openai_responses"
    url = "https://api.openai.com/v1/responses"

    def body(self, prompt, system, temperature, max_tokens, seed):
        return {"model": self.model,
                "input": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                "max_output_tokens": max_tokens, "reasoning": {"effort": self.effort}, "store": False}

    def headers(self):
        return {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}

    def text(self, raw):
        return "".join(p.get("text", "") for item in raw.get("output") or [] if item.get("type") in (None, "message")
                       for p in item.get("content") or [] if p.get("type") == "output_text")


class Claude(Client):
    """Claude Messages API at the given effort, with no thinking before the answer; the models used take no
    temperature."""

    provider = "anthropic_messages"
    url = "https://api.anthropic.com/v1/messages"

    def body(self, prompt, system, temperature, max_tokens, seed):
        return {"model": self.model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}],
                "thinking": {"type": "between_tools"}, "output_config": {"effort": self.effort}, "system": system}

    def headers(self):
        return {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}

    def text(self, raw):
        return "\n".join(p.get("text", "") for p in raw.get("content") or [] if p.get("type") == "text")


class Gemini(Client):
    """Gemini API (generateContent) at the given thinking level."""

    provider = "gemini_native"
    url = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def body(self, prompt, system, temperature, max_tokens, seed):
        config = {"maxOutputTokens": max_tokens, "thinkingConfig": {"thinkingLevel": self.effort}}
        if temperature is not None:
            config["temperature"] = temperature
        return {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": config,
                "systemInstruction": {"parts": [{"text": system}]}}

    def headers(self):
        return {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}

    def text(self, raw):
        for cand in raw.get("candidates") or []:
            parts = (cand.get("content") or {}).get("parts") or []
            return "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return ""


class Vertex(Client):
    """Chat completions on Vertex AI (Google Cloud credentials; GOOGLE_CLOUD_PROJECT), with thinking off."""

    provider = "vertex_chat"
    url = ("https://aiplatform.googleapis.com/v1/projects/{project}/locations/global/endpoints/openapi/"
           "chat/completions")
    _credentials = None

    def body(self, prompt, system, temperature, max_tokens, seed):
        return {"model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                "temperature": temperature, "max_tokens": max_tokens, "seed": seed,
                "chat_template_kwargs": {"thinking": False}}

    def headers(self):
        import google.auth
        import google.auth.transport.requests
        with self.lock:
            if Vertex._credentials is None:
                Vertex._credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
            if not Vertex._credentials.valid:
                Vertex._credentials.refresh(google.auth.transport.requests.Request())
        return {"Authorization": f"Bearer {Vertex._credentials.token}"}

    def post(self, body):
        self.url = self.url.replace("{project}", os.environ["GOOGLE_CLOUD_PROJECT"])
        return super().post(body)

    def text(self, raw):
        return ((raw.get("choices") or [{}])[0].get("message") or {}).get("content") or ""


PROVIDERS = {"openai": OpenAI, "anthropic": Claude, "gemini": Gemini, "vertex": Vertex}
