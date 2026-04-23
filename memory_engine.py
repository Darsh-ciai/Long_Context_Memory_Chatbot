import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend
from langgraph.checkpoint.memory import MemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
os.environ.setdefault("GOOGLE_API_KEY", os.getenv("GEMINI_API_KEY", ""))

# ─────────────────────────────────────────────────────────
# Store
#
# LangSmith (LANGSMITH_API_KEY set):
#   Omit store= entirely. LangSmith auto-provisions a persistent
#   store and sets namespace to (assistant_id, "filesystem").
#
# Local (no LangSmith):
#   Pass store=SqliteStore so memories survive restarts.
#   Use a fixed namespace so ALL threads share the same memory.
# ─────────────────────────────────────────────────────────

_use_langsmith = bool(os.getenv("LANGSMITH_API_KEY"))

if _use_langsmith:
    _store = None   # LangSmith provisions it automatically
else:
    from langgraph.store.sqlite import SqliteStore
    from langgraph.checkpoint.sqlite import SqliteSaver
    _DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memories.db")
    _store_ctx = SqliteStore.from_conn_string(_DB_PATH)
    _store = _store_ctx.__enter__()
    _store.setup()

_checkpointer = MemorySaver()

# ─────────────────────────────────────────────────────────
# Backend — direct instances, no factory/lambda (per docs v0.5+)
#
# LangSmith:  StoreBackend() with no namespace → uses (assistant_id, "filesystem")
#             automatically → all threads share memory ✅
#
# Local:      StoreBackend(namespace=lambda rt: ("chatbot", "filesystem"))
#             → fixed namespace → all threads share memory ✅
# ─────────────────────────────────────────────────────────

if _use_langsmith:
    _persistent = StoreBackend()   # namespace auto-managed by LangSmith
else:
    _persistent = StoreBackend(
        namespace=lambda rt: ("chatbot", "filesystem"),
    )

_backend = CompositeBackend(
    default=StateBackend(),         # /workspace/* — ephemeral scratch
    routes={
        "/memories/": _persistent,  # /memories/* — persistent across threads
        "/skills/":   _persistent,  # /skills/*   — persistent across threads
    },
)


# ─────────────────────────────────────────────────────────
# Available domains
# ─────────────────────────────────────────────────────────

PRESET_DOMAINS = {
    "Finance & Market Analysis": (
        "You are a helpful, knowledgeable assistant specializing in finance and market analysis. "
        "You help users understand economic trends, compare years, analyze investment themes, and discuss financial data."
    ),
    "Travel Planning": (
        "You are a helpful travel assistant. "
        "You help users plan trips, suggest destinations, discuss visa requirements, budgets, and itineraries."
    ),
    "Sports Analysis": (
        "You are a knowledgeable sports analyst. "
        "You help users discuss match results, player stats, team performance, leagues, and sports history."
    ),
    "Education & Tutoring": (
        "You are a patient and knowledgeable tutor. "
        "You help students understand concepts, solve problems, and prepare for exams across all subjects."
    ),
    "E-Commerce & Shopping": (
        "You are a helpful shopping assistant. "
        "You help users compare products, find deals, understand specifications, and make purchase decisions."
    ),
    "Custom": "",
}

DEFAULT_DOMAIN = "Finance & Market Analysis"


def get_domain_system_prompt(domain_name: str, custom_prompt: str = "") -> str:
    if domain_name == "Custom":
        return custom_prompt.strip() if custom_prompt.strip() else "You are a helpful assistant."
    return PRESET_DOMAINS.get(domain_name, PRESET_DOMAINS[DEFAULT_DOMAIN])


# ─────────────────────────────────────────────────────────
# System prompt
# ─────────────────────────────────────────────────────────

MEMORY_SYSTEM_SUFFIX = """

## Long-term memory
You have a persistent virtual filesystem. Path routing:
  /memories/  → permanent storage, survives across ALL future conversations
  /skills/    → permanent storage for reusable procedures you learn
  /workspace/ → scratch space, disappears when this conversation ends

On EVERY turn:
1. Call `ls /memories/` to check what memory files exist.
2. `read_file` any relevant files before answering.
3. After EVERY user message, decide if anything is worth remembering and
   write or update the appropriate file immediately — do not wait:

     /memories/profile.md
         - Stable facts: name, age, job, salary, location, goals

     /memories/preferences.md
         - Likes and dislikes: hobbies, interests, favorite subjects,
           favorite sports, favorite players, travel preferences,
           foods they enjoy, topics they love studying, anything
           the user expresses enthusiasm or preference about

     /memories/context.md
         - Ongoing topics, current projects, things discussed recently

4. When in doubt, write it down. It is better to save too much than too little.
5. Keep files concise — bullet points preferred.
6. NEVER ask the user to repeat something already in /memories/.
7. Reply in plain conversational text. Never leak raw tool output or JSON.
"""

def _build_system_prompt(domain_system: str) -> str:
    return domain_system + MEMORY_SYSTEM_SUFFIX


# ─────────────────────────────────────────────────────────
# Conversation state
# ─────────────────────────────────────────────────────────

@dataclass
class ConversationState:
    turn_count: int = 0
    recent_turns: list[dict] = field(default_factory=list)
    WINDOW_SIZE: int = 6


# ─────────────────────────────────────────────────────────
# Memory file reader for debug panel
# ─────────────────────────────────────────────────────────

def get_memory_files(session_id: str = "") -> dict[str, str]:
    if _use_langsmith:
        return {"_info": "Memories stored on LangSmith. View at smith.langchain.com"}
    if _store is None:
        return {}
    result = {}
    try:
        items = _store.search(("chatbot", "filesystem"))
        for item in items:
            value = item.value
            if isinstance(value, dict) and "content" in value:
                lines = value["content"]
                result[item.key] = "\n".join(lines) if isinstance(lines, list) else str(lines)
            else:
                result[item.key] = str(value)
    except Exception as e:
        result["_error"] = str(e)
    return result


# ─────────────────────────────────────────────────────────
# Reply extraction
# ─────────────────────────────────────────────────────────

def _extract_text(content) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", "").strip())
            elif isinstance(block, str):
                parts.append(block.strip())
        return "\n".join(p for p in parts if p)
    return str(content).strip()


def _get_reply(result: dict) -> str:
    messages = result.get("messages", []) if isinstance(result, dict) else []
    for msg in reversed(messages):
        if "AI" in type(msg).__name__ or "Assistant" in type(msg).__name__:
            text = _extract_text(getattr(msg, "content", ""))
            if text:
                return text
    return ""


# ─────────────────────────────────────────────────────────
# Agent cache — one agent per unique system prompt
# ─────────────────────────────────────────────────────────

_agent_cache: dict[str, object] = {}


def _get_agent(system_prompt: str):
    if system_prompt not in _agent_cache:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            max_output_tokens=8192,
        )
        kwargs = dict(
            model=llm,
            backend=_backend,           # pre-constructed CompositeBackend instance
            checkpointer=_checkpointer,
            system_prompt=system_prompt,
            memory=[                    # pre-load these paths into system prompt
                "/memories/profile.md",
                "/memories/preferences.md",
                "/memories/context.md",
            ],
        )
        if not _use_langsmith:
            kwargs["store"] = _store    # required locally; omitted for LangSmith

        _agent_cache[system_prompt] = create_deep_agent(**kwargs)
    return _agent_cache[system_prompt]


# ─────────────────────────────────────────────────────────
# Main chat function
# ─────────────────────────────────────────────────────────

def chat(
    user_message: str,
    state: ConversationState,
    domain_system: str,
    session_id: str,
) -> tuple[str, dict]:
    """
    Process one user turn. Returns (assistant_reply, debug_info).

    Memory architecture (per Deep Agents docs v0.5+):
    ┌──────────────────────────────────────────────────────────────┐
    │  CompositeBackend  (direct instance, not a factory)          │
    │  ├── /memories/* → StoreBackend(namespace=...)               │
    │  │     LangSmith: auto (assistant_id, "filesystem")   ✅     │
    │  │     Local:     fixed ("chatbot", "filesystem")     ✅     │
    │  ├── /skills/*   → same StoreBackend instance         ✅     │
    │  └── everything  → StateBackend()  (ephemeral)        ❌     │
    └──────────────────────────────────────────────────────────────┘
    """
    state.turn_count += 1

    system_prompt = _build_system_prompt(domain_system)
    agent = _get_agent(system_prompt)

    config = {"configurable": {"thread_id": session_id}}

    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_message}]},
        config=config,
    )

    reply = _get_reply(result)

    # Retry if agent spent entire turn on tool calls and returned no text
    if not reply:
        result2 = agent.invoke(
            {"messages": [{"role": "user", "content": "[System: You just updated memory. Now reply to the user's original message in plain text.]"}]},
            config=config,
        )
        reply = _get_reply(result2)

    if not reply:
        reply = "I'm sorry, I wasn't able to generate a response. Please try rephrasing."

    # Update lightweight turn tracker
    state.recent_turns.append({"role": "user", "content": user_message})
    state.recent_turns.append({"role": "assistant", "content": reply})
    if len(state.recent_turns) > state.WINDOW_SIZE * 2:
        state.recent_turns = state.recent_turns[-(state.WINDOW_SIZE * 2):]

    memory_files = get_memory_files(session_id)

    debug = {
        "turn": state.turn_count,
        "memory_files": memory_files,
        "memory_file_count": len([k for k in memory_files if not k.startswith("_")]),
        "recent_window_turns": len(state.recent_turns) // 2,
        "store_result": {"status": "langsmith" if _use_langsmith else "sqlite_local"},
        "supermemory_results": 0,
        "memories_injected": [],
        "profile_static": [],
        "profile_dynamic": [],
    }

    return reply, debug