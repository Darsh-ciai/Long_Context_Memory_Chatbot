import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
os.environ.setdefault("GOOGLE_API_KEY", os.getenv("GEMINI_API_KEY", ""))

_use_langsmith = bool(os.getenv("LANGSMITH_API_KEY"))

# ─────────────────────────────────────────────────────────
# Checkpointer
#
# MemorySaver is kept at module level — it is stateless
# configuration, not data, so it is safe to share across
# reruns and does not need to live in session_state.
# ─────────────────────────────────────────────────────────

_checkpointer = MemorySaver()


# ─────────────────────────────────────────────────────────
# Store factory
#
# Called once by the Streamlit app and stored in
# st.session_state so the same instance survives reruns.
#
# LangSmith: returns None — the platform provisions its own
#            store automatically.
# Local:     returns a fresh InMemoryStore instance.
# ─────────────────────────────────────────────────────────

def create_store():
    """
    Create and return the LangGraph store for this session.
    The caller (app.py) is responsible for keeping this instance
    alive in st.session_state across Streamlit reruns.
    """
    if _use_langsmith:
        return None
    return InMemoryStore()


# ─────────────────────────────────────────────────────────
# Backend — direct instances (deepagents >= 0.5.0)
#
# From 0.5.0 onwards, StateBackend and StoreBackend resolve
# their runtime context (state, store) internally via
# LangGraph's get_config() / get_store() helpers.
# Passing a runtime argument is deprecated and causes tool
# call failures in 0.5.x — use direct instances instead.
#
# Namespace ("chatbot", "filesystem") means ALL threads for
# this user share the same memory — truly cross-conversation.
# ─────────────────────────────────────────────────────────

_backend = CompositeBackend(
    default=StateBackend(),
    routes={
        "/memories/": StoreBackend(
            namespace=lambda rt: ("chatbot", "filesystem"),
        ),
        "/skills/": StoreBackend(
            namespace=lambda rt: ("chatbot", "filesystem"),
        ),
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
# System prompt — memory suffix
#
# Pure DeepAgents style: the agent is instructed to use
# ls / read_file / write_file tools to manage memory.
# The system does NOT inject memory into the prompt.
# The agent actively queries the filesystem each turn.
# ─────────────────────────────────────────────────────────

MEMORY_SYSTEM_SUFFIX = """

## Long-term memory
You have a persistent virtual filesystem. Path routing:
  /memories/  → permanent storage, survives across ALL future conversations
  /skills/    → permanent storage for reusable procedures you learn
  /workspace/ → scratch space, disappears when this conversation ends

### CRITICAL — every turn must end with a text reply to the user.
Tool calls (ls, read_file, write_file) and your text reply MUST happen
in the same turn. Do not end a turn on a tool call alone. After finishing
all tool calls, always write a plain conversational reply before finishing.

### Memory read
At the START of every turn:
1. `ls /memories/` — check which files exist.
2. `read_file` any relevant files (profile, preferences, context).
3. Use the contents to personalise your reply.
4. NEVER ask the user to repeat something already in /memories/.

### Memory write
After reading and before replying, decide if anything is worth saving:
  /memories/profile.md      — stable facts: name, age, job, salary, location, goals
  /memories/preferences.md  — likes/dislikes: hobbies, travel, sports, food, topics
  /memories/context.md      — ongoing topics, current projects, things discussed recently

Only write if the information is stable, reusable, or non-trivial.
Do not write one-off small talk or duplicate information already stored.
Read the existing file first to check for duplicates; update in place if changed.
Keep files concise — bullet points preferred.

### Reply rule
Always end with a plain conversational text reply to the user.
Never leak raw tool output, file contents, or JSON into your reply.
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
#
# Accepts the store as a parameter — reads from the same
# InMemoryStore instance the agent writes to.
# ─────────────────────────────────────────────────────────

def get_memory_files(store, session_id: str = "") -> dict[str, str]:
    """
    Read all persisted memory files from the LangGraph store.

    Args:
        store: The InMemoryStore instance owned by the caller
               (st.session_state.lm_store in app.py).
               Pass None when running on LangSmith.
        session_id: Unused locally; kept for API compatibility.
    """
    if _use_langsmith:
        return {"_info": "Memories stored on LangSmith. View at smith.langchain.com"}
    if store is None:
        return {}
    result = {}
    try:
        items = store.search(("chatbot", "filesystem"))
        for item in items:
            value = item.value
            # DeepAgents StoreBackend writes files as {"content": [...lines]}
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
# Agent factory
#
# Takes the store and agent_cache dict as parameters so
# neither lives as a module-level singleton.
#
# agent_cache: dict[system_prompt_str, agent]
#   — owned by the caller (st.session_state.agent_cache)
#   — survives Streamlit reruns because it lives in session_state
#   — keyed by system_prompt so domain switches get a fresh agent
#
# store: InMemoryStore instance owned by the caller
#   — same instance for every call within a session
#   — passed to create_deep_agent so the StoreBackend writes there
# ─────────────────────────────────────────────────────────

def _get_agent(system_prompt: str, store, agent_cache: dict):
    if system_prompt not in agent_cache:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            max_output_tokens=8192,
        )
        # memory=[] intentionally omitted — pre-loading files that don't
        # yet exist corrupts the agent's message state and produces a
        # silent empty AIMessage. The system prompt instructs the agent
        # to call ls + read_file itself, handling both the "files exist"
        # and "files don't exist yet" cases cleanly.
        kwargs = dict(
            model=llm,
            backend=_backend,
            checkpointer=_checkpointer,
            system_prompt=system_prompt,
        )
        if not _use_langsmith:
            kwargs["store"] = store      # InMemoryStore for local; omit for LangSmith

        agent_cache[system_prompt] = create_deep_agent(**kwargs)
    return agent_cache[system_prompt]


# ─────────────────────────────────────────────────────────
# Main chat function
# ─────────────────────────────────────────────────────────

def chat(
    user_message: str,
    state: ConversationState,
    domain_system: str,
    session_id: str,
    store,
    agent_cache: dict,
) -> tuple[str, dict]:
    """
    Process one user turn. Returns (assistant_reply, debug_info).

    Args:
        user_message:  The user's input text.
        state:         ConversationState held in st.session_state.
        domain_system: System prompt prefix for the active domain.
        session_id:    LangGraph thread_id for this chat session.
        store:         The InMemoryStore instance from st.session_state.
                       Pass None when running on LangSmith.
        agent_cache:   dict held in st.session_state for agent reuse
                       across Streamlit reruns.

    Memory architecture — DeepAgents style with LangGraph store:
    ┌──────────────────────────────────────────────────────────────┐
    │  Backend factory (receives Runtime at each invocation)       │
    │  └── CompositeBackend                                        │
    │       ├── /memories/* → StoreBackend → store (caller-owned)  │
    │       ├── /skills/*   → StoreBackend → store (caller-owned)  │
    │       └── default     → StateBackend → ephemeral             │
    └──────────────────────────────────────────────────────────────┘

    The agent owns all memory reads and writes via filesystem tools
    (ls, read_file, write_file / edit_file). No external injection.
    """
    state.turn_count += 1

    system_prompt = _build_system_prompt(domain_system)
    agent = _get_agent(system_prompt, store, agent_cache)
    config = {"configurable": {"thread_id": session_id}}

    import traceback

    reply = ""
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_message}]},
            config=config,
        )
        reply = _get_reply(result)

        # Diagnostic: log every message in the result so we can see what
        # the agent produced (tool calls, tool results, text blocks, errors).
        print(f"\n─── Turn {state.turn_count} | thread={session_id} ───")
        for msg in result.get("messages", []):
            role = type(msg).__name__
            content = getattr(msg, "content", "")
            tool_calls = getattr(msg, "tool_calls", [])
            if tool_calls:
                for tc in tool_calls:
                    print(f"  [{role}] TOOL CALL → {tc.get('name','?')}({tc.get('args',{})})")
            elif content:
                preview = str(content)[:200].replace("\n", " ")
                print(f"  [{role}] {preview}")
            else:
                print(f"  [{role}] (no content)")
        print(f"  → extracted reply: {repr(reply[:100]) if reply else '(empty)'}")

    except Exception as e:
        print(f"\n─── Turn {state.turn_count} EXCEPTION ───")
        traceback.print_exc()
        reply = ""

    # If the agent produced no text (spent the turn on tool calls only,
    # or hit an error), nudge it with an empty assistant turn so it
    # continues to text without re-triggering the full tool chain.
    if not reply:
        try:
            print(f"  → no reply, sending nudge...")
            result2 = agent.invoke(
                {"messages": [{"role": "assistant", "content": ""}]},
                config=config,
            )
            reply = _get_reply(result2)
            print(f"  → nudge reply: {repr(reply[:100]) if reply else '(still empty)'}")

            # Log nudge messages too
            for msg in result2.get("messages", []):
                role = type(msg).__name__
                content = getattr(msg, "content", "")
                tool_calls = getattr(msg, "tool_calls", [])
                if tool_calls:
                    for tc in tool_calls:
                        print(f"  [{role}] TOOL CALL → {tc.get('name','?')}({tc.get('args',{})})")
                elif content:
                    preview = str(content)[:200].replace("\n", " ")
                    print(f"  [{role}] {preview}")
        except Exception as e:
            print(f"  → nudge EXCEPTION:")
            traceback.print_exc()

    if not reply:
        reply = "I'm sorry, I wasn't able to generate a response. Please try rephrasing."

    # Update lightweight turn tracker
    state.recent_turns.append({"role": "user", "content": user_message})
    state.recent_turns.append({"role": "assistant", "content": reply})
    if len(state.recent_turns) > state.WINDOW_SIZE * 2:
        state.recent_turns = state.recent_turns[-(state.WINDOW_SIZE * 2):]

    memory_files = get_memory_files(store, session_id)

    debug = {
        "turn": state.turn_count,
        "memory_files": memory_files,
        "memory_file_count": len([k for k in memory_files if not k.startswith("_")]),
        "recent_window_turns": len(state.recent_turns) // 2,
        "store_result": {"status": "langsmith" if _use_langsmith else "inmemory_local"},
        "supermemory_results": 0,
        "memories_injected": [],
        "profile_static": [],
        "profile_dynamic": [],
    }

    return reply, debug