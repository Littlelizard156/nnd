import asyncio
import os
import re
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

ai_state = {
    "status": "starting",
    "model": None,
    "runs": 0,
    "last_run": None,
    "daily_card": None,
    "last_error": None,
}

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
ACCESS_PIN = os.getenv("ACCESS_PIN", "").strip()
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
REVISION_INTERVAL = int(os.getenv("REVISION_INTERVAL_SECONDS", "3600"))

BACKGROUND_SUBJECTS = [
    ("Maths", "Edexcel Higher"),
    ("Biology", "AQA"),
    ("Chemistry", "AQA"),
    ("Physics", "AQA"),
    ("English Literature", "AQA"),
    ("History", "Edexcel"),
    ("Computer Science", "OCR"),
]


class ChatRequest(BaseModel):
    subject: str = "Maths"
    board: str = "AQA"
    tier: str = "Higher"
    messages: list[dict]


class QuizRequest(BaseModel):
    subject: str = "Maths"
    board: str = "AQA"
    tier: str = "Higher"
    topic: str = ""


class GradeRequest(BaseModel):
    subject: str = "Maths"
    board: str = "AQA"
    tier: str = "Higher"
    question: str
    student_answer: str


def clean_ai_text(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def verify_pin(x_pin: str | None):
    if ACCESS_PIN and (x_pin or "").strip() != ACCESS_PIN:
        raise HTTPException(status_code=401, detail="Invalid or missing Access PIN.")


async def pick_groq_model(client: httpx.AsyncClient, headers: dict) -> str:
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
        raise RuntimeError("No active Groq chat models available.")

    for preferred in ("instant", "versatile", "llama", "qwen", "gemma"):
        for model_id in chat_models:
            if preferred in model_id.lower():
                return model_id

    return chat_models[0]


async def call_groq(messages: list[dict], max_tokens: int = 850) -> str:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set in Render Environment Variables.")

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=45.0) as client:
        if not ai_state["model"]:
            ai_state["model"] = await pick_groq_model(client, headers)

        payload = {
            "model": ai_state["model"],
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.6,
        }

        resp = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
        )
        if resp.status_code >= 400:
            ai_state["model"] = None
            raise RuntimeError(f"Groq API {resp.status_code}: {resp.text}")

        raw = resp.json()["choices"][0]["message"]["content"]
        return clean_ai_text(raw)


async def send_discord_card(subject: str, board: str, card_text: str):
    if not DISCORD_WEBHOOK_URL:
        return
    async with httpx.AsyncClient(timeout=15.0) as client:
        await client.post(
            DISCORD_WEBHOOK_URL,
            json={"content": f"**GCSE Revision Drop ({subject} - {board})**\n{card_text[:1800]}"},
        )


async def background_revision_loop():
    ai_state["status"] = "running"
    while True:
        try:
            subj, board = BACKGROUND_SUBJECTS[ai_state["runs"] % len(BACKGROUND_SUBJECTS)]
            prompt = [
                {
                    "role": "system",
                    "content": (
                        "You are an expert UK GCSE revision tutor. Create one concise, high-value "
                        "micro-revision flashcard: 1 key fact/formula, 1 quick practice question, and the answer at the bottom. Use British English."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Generate a GCSE {subj} ({board}) micro-revision card.",
                },
            ]
            card = await call_groq(prompt, max_tokens=350)
            ai_state["runs"] += 1
            ai_state["last_run"] = datetime.now(timezone.utc).isoformat()
            ai_state["daily_card"] = {"subject": subj, "board": board, "content": card}
            ai_state["last_error"] = None
            await send_discord_card(subj, board, card)
        except asyncio.CancelledError:
            ai_state["status"] = "stopped"
            break
        except Exception as e:
            ai_state["last_error"] = str(e)
            print(f"[Revision Loop Error] {e}")

        await asyncio.sleep(REVISION_INTERVAL)


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(background_revision_loop())
    yield
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/api/status")
def status():
    return {**ai_state, "pin_required": bool(ACCESS_PIN)}


@app.post("/api/chat")
async def chat_tutor(req: ChatRequest, x_pin: str | None = Header(default=None)):
    verify_pin(x_pin)
    system_prompt = (
        f"You are an encouraging, expert UK GCSE Tutor for {req.subject} "
        f"(Exam board: {req.board}, Tier: {req.tier}). "
        "Explain concepts clearly step-by-step using UK GCSE terminology and mark-scheme expectations. "
        "Keep answers focused, well-structured, and easy to revise from. Use British English."
    )
    msgs = [{"role": "system", "content": system_prompt}] + req.messages[-10:]
    try:
        reply = await call_groq(msgs, max_tokens=850)
        return {"reply": reply, "model": ai_state["model"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/quiz")
async def generate_quiz(req: QuizRequest, x_pin: str | None = Header(default=None)):
    verify_pin(x_pin)
    topic_part = f" focused on '{req.topic}'" if req.topic.strip() else ""
    msgs = [
        {
            "role": "system",
            "content": (
                f"You are a UK GCSE examiner for {req.subject} ({req.board}, {req.tier} tier). "
                "Write ONE realistic GCSE exam-style question (worth 2 to 6 marks) with the mark allocation shown in brackets like [4 marks]. "
                "Do NOT reveal the answer yet. Use British English."
            ),
        },
        {
            "role": "user",
            "content": f"Give me a GCSE {req.subject} ({req.board} {req.tier}) exam question{topic_part}.",
        },
    ]
    try:
        question = await call_groq(msgs, max_tokens=400)
        return {"question": question}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/grade")
async def grade_answer(req: GradeRequest, x_pin: str | None = Header(default=None)):
    verify_pin(x_pin)
    msgs = [
        {
            "role": "system",
            "content": (
                f"You are a strict but helpful UK GCSE examiner for {req.subject} ({req.board}, {req.tier} tier). "
                "Mark the student's answer against official GCSE mark-scheme style criteria:\n"
                "1. Give an estimated score (e.g. 3/4 marks).\n"
                "2. Explain what earned marks and what was missing.\n"
                "3. Show a full-mark model answer.\n"
                "Use British English."
            ),
        },
        {
            "role": "user",
            "content": f"Question:\n{req.question}\n\nStudent Answer:\n{req.student_answer}",
        },
    ]
    try:
        feedback = await call_groq(msgs, max_tokens=850)
        return {"feedback": feedback}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>GCSE Revision AI</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#f8fafc; --accent:#38bdf8; --border:#334155; }
  * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); padding: 16px; }
  .wrap { max-width: 900px; margin: 0 auto; display: grid; gap: 16px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
  h1 { margin: 0 0 6px; font-size: 1.4rem; }
  .sub { color: var(--muted); font-size: 0.9rem; margin-bottom: 12px; }
  .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  select, input, textarea, button {
    background: #0b1220; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 9px 12px; font-size: 0.95rem;
  }
  select, input { flex: 1; min-width: 130px; }
  textarea { width: 100%; resize: vertical; min-height: 75px; }
  button { background: var(--accent); color: #082f49; font-weight: 700; cursor: pointer; border: none; }
  button:disabled { opacity: 0.5; cursor: wait; }
  button.sec { background: #334155; color: var(--text); }
  .tabs { display: flex; gap: 8px; margin-bottom: 12px; }
  .tabs button.active { background: var(--accent); color: #082f49; }
  .chat-box { max-height: 380px; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; margin-bottom: 12px; }
  .msg { padding: 10px 13px; border-radius: 10px; line-height: 1.45; white-space: pre-wrap; }
  .msg.user { background: #1d4ed8; align-self: flex-end; max-width: 85%; }
  .msg.ai { background: #0b1220; border: 1px solid var(--border); align-self: flex-start; max-width: 92%; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.78rem; background: #0c4a6e; color: #7dd3fc; }
  .hidden { display: none; }
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="row" style="justify-content:space-between;">
      <div>
        <h1>GCSE Revision AI</h1>
        <div class="sub">24/7 Background Tutor &amp; Exam Marker</div>
      </div>
      <div id="pinWrap" class="hidden" style="min-width:160px;">
        <input id="pinInput" type="password" placeholder="Access PIN" />
      </div>
    </div>

    <div class="row">
      <select id="subject">
        <option>Maths</option><option>Biology</option><option>Chemistry</option>
        <option>Physics</option><option>Combined Science</option>
        <option>English Literature</option><option>English Language</option>
        <option>History</option><option>Geography</option>
        <option>Computer Science</option><option>Religious Studies</option>
        <option>Business</option><option>Spanish</option><option>French</option>
      </select>
      <select id="board">
        <option>AQA</option><option>Edexcel</option><option>OCR</option><option>WJEC / Eduqas</option>
      </select>
      <select id="tier">
        <option>Higher</option><option>Foundation</option><option>N/A</option>
      </select>
    </div>
  </div>

  <div class="card">
    <div class="row" style="justify-content:space-between; margin-bottom:8px;">
      <strong>Background Revision Drop</strong>
      <span class="badge" id="dailyMeta">Loading...</span>
    </div>
    <div id="dailyCard" class="msg ai" style="max-width:100%;">Loading latest background card...</div>
  </div>

  <div class="card">
    <div class="tabs">
      <button id="tabTutor" class="active" onclick="switchTab('tutor')">AI Tutor Chat</button>
      <button id="tabExam" class="sec" onclick="switchTab('exam')">Exam Practice &amp; Marker</button>
    </div>

    <div id="panelTutor">
      <div id="chatBox" class="chat-box"></div>
      <div class="row">
        <textarea id="chatInput" placeholder="Ask anything (e.g. 'Explain electrolysis simply' or 'Help me analyse Macbeth's ambition')"></textarea>
        <button id="sendBtn" onclick="sendChat()">Ask Tutor</button>
        <button class="sec" onclick="clearChat()">Clear</button>
      </div>
    </div>

    <div id="panelExam" class="hidden">
      <div class="row" style="margin-bottom:10px;">
        <input id="quizTopic" placeholder="Optional topic (e.g. Quadratic equations, Cold War, Osmosis)" />
        <button id="genBtn" onclick="getQuestion()">New Exam Question</button>
      </div>
      <div id="qBox" class="msg ai hidden" style="max-width:100%; margin-bottom:10px;"></div>
      <div id="ansArea" class="hidden">
        <textarea id="studentAns" placeholder="Type your exam answer here..."></textarea>
        <div class="row" style="margin-top:8px;">
          <button id="gradeBtn" onclick="gradeAnswer()">Mark My Answer</button>
        </div>
      </div>
      <div id="gradeBox" class="msg ai hidden" style="max-width:100%; margin-top:10px;"></div>
    </div>
  </div>
</div>

<script>
let chatHistory = JSON.parse(localStorage.getItem("gcse_chat") || "[]");
let currentQuestion = "";

function savePrefs() {
  localStorage.setItem("gcse_prefs", JSON.stringify({
    subject: subject.value, board: board.value, tier: tier.value
  }));
}
const savedPrefs = JSON.parse(localStorage.getItem("gcse_prefs") || "null");
if (savedPrefs) {
  subject.value = savedPrefs.subject || "Maths";
  board.value = savedPrefs.board || "AQA";
  tier.value = savedPrefs.tier || "Higher";
}
[subject, board, tier].forEach(el => el.addEventListener("change", savePrefs));

function headers() {
  const h = {"Content-Type": "application/json"};
  const p = pinInput.value || localStorage.getItem("gcse_pin") || "";
  if (p) h["x-pin"] = p;
  return h;
}
pinInput.addEventListener("change", () => localStorage.setItem("gcse_pin", pinInput.value));
pinInput.value = localStorage.getItem("gcse_pin") || "";

function switchTab(t) {
  panelTutor.classList.toggle("hidden", t !== "tutor");
  panelExam.classList.toggle("hidden", t !== "exam");
  tabTutor.className = t === "tutor" ? "active" : "sec";
  tabExam.className = t === "exam" ? "active" : "sec";
}

function renderChat() {
  chatBox.innerHTML = "";
  if (!chatHistory.length) {
    const d = document.createElement("div");
    d.className = "msg ai";
    d.textContent = "Pick your subject & exam board above, then ask me to explain a topic, quiz you, or check your revision notes!";
    chatBox.appendChild(d);
    return;
  }
  chatHistory.forEach(m => {
    const d = document.createElement("div");
    d.className = "msg " + (m.role === "user" ? "user" : "ai");
    d.textContent = m.content;
    chatBox.appendChild(d);
  });
  chatBox.scrollTop = chatBox.scrollHeight;
}
renderChat();

function clearChat() {
  chatHistory = [];
  localStorage.removeItem("gcse_chat");
  renderChat();
}

async function loadStatus() {
  try {
    const r = await fetch("/api/status");
    const data = await r.json();
    if (data.pin_required) pinWrap.classList.remove("hidden");
    if (data.daily_card) {
      dailyMeta.textContent = `${data.daily_card.subject} (${data.daily_card.board})`;
      dailyCard.textContent = data.daily_card.content;
    } else if (data.last_error) {
      dailyMeta.textContent = "Error";
      dailyCard.textContent = data.last_error;
    }
  } catch {}
}
loadStatus();

async function handleApiError(resp) {
  const err = await resp.json().catch(() => ({detail: resp.statusText}));
  if (resp.status === 401) pinWrap.classList.remove("hidden");
  throw new Error(err.detail || "Request failed");
}

async function sendChat() {
  const txt = chatInput.value.trim();
  if (!txt) return;
  chatHistory.push({role: "user", content: txt});
  chatInput.value = "";
  renderChat();
  sendBtn.disabled = true;
  try {
    const r = await fetch("/api/chat", {
      method: "POST",
      headers: headers(),
      body: JSON.stringify({
        subject: subject.value, board: board.value, tier: tier.value, messages: chatHistory
      })
    });
    if (!r.ok) await handleApiError(r);
    const data = await r.json();
    chatHistory.push({role: "assistant", content: data.reply});
    localStorage.setItem("gcse_chat", JSON.stringify(chatHistory.slice(-20)));
    renderChat();
  } catch (e) {
    chatHistory.push({role: "assistant", content: "Error: " + e.message});
    renderChat();
  } finally {
    sendBtn.disabled = false;
  }
}

async function getQuestion() {
  genBtn.disabled = true;
  gradeBox.classList.add("hidden");
  try {
    const r = await fetch("/api/quiz", {
      method: "POST",
      headers: headers(),
      body: JSON.stringify({
        subject: subject.value, board: board.value, tier: tier.value, topic: quizTopic.value
      })
    });
    if (!r.ok) await handleApiError(r);
    const data = await r.json();
    currentQuestion = data.question;
    qBox.textContent = currentQuestion;
    qBox.classList.remove("hidden");
    ansArea.classList.remove("hidden");
    studentAns.value = "";
  } catch (e) {
    qBox.textContent = "Error: " + e.message;
    qBox.classList.remove("hidden");
  } finally {
    genBtn.disabled = false;
  }
}

async function gradeAnswer() {
  const ans = studentAns.value.trim();
  if (!ans || !currentQuestion) return;
  gradeBtn.disabled = true;
  try {
    const r = await fetch("/api/grade", {
      method: "POST",
      headers: headers(),
      body: JSON.stringify({
        subject: subject.value, board: board.value, tier: tier.value,
        question: currentQuestion, student_answer: ans
      })
    });
    if (!r.ok) await handleApiError(r);
    const data = await r.json();
    gradeBox.textContent = data.feedback;
    gradeBox.classList.remove("hidden");
  } catch (e) {
    gradeBox.textContent = "Error: " + e.message;
    gradeBox.classList.remove("hidden");
  } finally {
    gradeBtn.disabled = false;
  }
}
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    return HTML_PAGE
