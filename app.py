import asyncio
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import httpx
from fastapi import FastAPI

ai_state = {
    "status": "starting",
    "runs": 0,
    "last_run": None,
    "last_output": None,
    "last_error": None,
}

# Set this in Render's Environment Variables tab
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")


async def run_ai_step():
    """Put your background AI logic here."""
    if not GROQ_API_KEY:
        return "Waiting for GROQ_API_KEY in Render Environment Variables."

    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "llama-3.1-8b-instant",
        "messages": [
            {"role": "system", "content": "You are an autonomous background assistant."},
            {"role": "user", "content": "Report status in one short sentence."},
        ],
        "max_tokens": 60,
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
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
            print(f"[AI #{ai_state['runs']}] {output}")
        except asyncio.CancelledError:
            ai_state["status"] = "stopped"
            break
        except Exception as e:
            ai_state["last_error"] = str(e)
            print(f"[AI Error] {e}")

        # Run every 5 minutes (300s) so you don't burn through free API rate limits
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