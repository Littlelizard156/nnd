import asyncio
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import httpx
from fastapi import FastAPI

ai_state = {
    "status": "starting",
    "model": None,
    "runs": 0,
    "last_run": None,
    "last_output": None,
    "last_error": None,
}

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()


async def pick_groq_model(client: httpx.AsyncClient, headers: dict) -> str:
    """Use GROQ_MODEL if set, otherwise auto-select an active text chat model."""
    custom_model = os.getenv("GROQ_MODEL", "").strip()
    if custom_model:
        return custom_model

    resp = await client.get("https://api.groq.com/openai/v1/models", headers=headers)
    if resp.status_code >= 400:
        raise RuntimeError(f"Groq /models error {resp.status_code}: {resp.text}")

    models = resp.json().get("data", [])
    skip_words = ("whisper", "tts", "playai", "orpheus", "guard", "safeguard", "embed", "rerank")
    chat_models = [
        m["id"]
        for m in models
        if m.get("active", True) and not any(w in m["id"].lower() for w in skip_words)
    ]

    if not chat_models:
        raise RuntimeError(f"No active chat models found: {[m.get('id') for m in models]}")

    for preferred in ("instant", "versatile", "llama", "qwen", "gemma"):
        for model_id in chat_models:
            if preferred in model_id.lower():
                return model_id

    return chat_models[0]


async def run_ai_step():
    if not GROQ_API_KEY:
        return "Waiting for GROQ_API_KEY in Render Environment Variables."

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        if not ai_state["model"]:
            ai_state["model"] = await pick_groq_model(client, headers)

        payload = {
            "model": ai_state["model"],
            "messages": [
                {"role": "system", "content": "You are an autonomous background assistant."},
                {"role": "user", "content": "Report status in one short sentence."},
            ],
            "max_tokens": 60,
        }

        resp = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
        )
        if resp.status_code >= 400:
            # Clear cached model in case it was retired
            ai_state["model"] = None
            raise RuntimeError(f"Groq API {resp.status_code}: {resp.text}")

        return resp.json()["choices"][0]["message"]["content"].strip()


async def background_ai_loop():
    ai_state["status"] = "running"
    while True:
        try:
            output = await run_ai_step()
            ai_state["runs"] += 1
            ai_state["last_run"] = datetime.now(timezone.utc).isoformat()
            ai_state["last_output"] = output
            ai_state["last_error"] = None
            print(f"[AI #{ai_state['runs']} | {ai_state['model']}] {output}")
        except asyncio.CancelledError:
            ai_state["status"] = "stopped"
            break
        except Exception as e:
            ai_state["last_error"] = str(e)
            print(f"[AI Error] {e}")

        await asyncio.sleep(300)


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(background_ai_loop())
    yield
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


app = FastAPI(lifespan=lifespan)


@app.get("/")
def dashboard():
    return ai_state


@app.get("/health")
def health():
    return {"ok": True}
