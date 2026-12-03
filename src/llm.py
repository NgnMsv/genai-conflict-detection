"""Thin wrapper around LLM APIs. Default provider: Google Gemini."""
import json
import os

PROVIDER = os.getenv("LLM_PROVIDER", "gemini")          # gemini | openai | anthropic | ollama | mock
MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")  # any model from ai.google.dev/gemini-api/docs/models
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))   # 0 = as deterministic as possible (Lecture 4)


def call_llm(prompt: str) -> str:
    """Send one prompt, return the raw text answer."""
    if PROVIDER == "gemini":
        from google import genai
        from google.genai import types
        client = genai.Client()  # reads GEMINI_API_KEY from the environment
        resp = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=TEMPERATURE,
                response_mime_type="application/json",
            ),
        )
        return resp.text
    if PROVIDER == "openai":
        from openai import OpenAI
        resp = OpenAI().chat.completions.create(
            model=MODEL, temperature=TEMPERATURE,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content
    if PROVIDER == "anthropic":
        import anthropic
        resp = anthropic.Anthropic().messages.create(
            model=MODEL, max_tokens=1024, temperature=TEMPERATURE,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text
    if PROVIDER == "ollama":
        import requests
        resp = requests.post("http://localhost:11434/api/chat", json={
            "model": MODEL, "format": "json", "stream": False,
            "options": {"temperature": TEMPERATURE},
            "messages": [{"role": "user", "content": prompt}],
        }, timeout=300)
        return resp.json()["message"]["content"]
    if PROVIDER == "mock":  # offline test, no API key needed
        return json.dumps({"conflicting_claim": "mock claim",
                           "conflict_type": "replication_failure",
                           "explanation": "Mock output for testing the pipeline."})
    raise ValueError(f"Unknown LLM_PROVIDER: {PROVIDER}")


def parse_json(text: str) -> dict:
    """Parse the model answer; tolerate ```json fences or extra text around the object."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1])
