"""Local Llama through Ollama (default) or Gemini, with optional structured output."""
import os
import httpx

def generate(prompt, schema=None):
    if os.getenv("LLM_PROVIDER", "ollama") == "ollama":
        body = {"model": os.getenv("LLM_MODEL", "llama3.1"), "stream": False, "options": {"num_ctx": 8192},
                "messages": [{"role": "user", "content": prompt}]}
        if schema:
            body["format"] = schema.model_json_schema()
        r = httpx.post(os.getenv("OLLAMA_URL", "http://localhost:11434") + "/api/chat", json=body, timeout=600)
        r.raise_for_status()
        text = r.json()["message"]["content"]
    else:
        from google import genai
        config = {"response_mime_type": "application/json", "response_schema": schema} if schema else None
        client = genai.Client()  # reads GEMINI_API_KEY
        text = client.models.generate_content(
            model=os.getenv("LLM_MODEL", "gemini-3.8-flash"), contents=prompt, config=config).text
    return schema.model_validate_json(text) if schema else text
