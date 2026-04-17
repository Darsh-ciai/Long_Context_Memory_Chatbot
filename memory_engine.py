import os
from dataclasses import dataclass, field
from google import genai
from google.genai import types
from dotenv import load_dotenv
from supermemory import Supermemory

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
memory_client=Supermemory(api_key=os.getenv("SUPERMEMORY_API_KEY"))

# Available domains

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
    "Custom": "",  # user fills in their own
}

DEFAULT_DOMAIN = "Finance & Market Analysis"

def get_domain_system_prompt(domain_name: str, custom_prompt: str = "") -> str:
    """Return the system base prompt for a given domain name."""
    if domain_name == "Custom":
        return custom_prompt.strip() if custom_prompt.strip() else "You are a helpful assistant."
    return PRESET_DOMAINS.get(domain_name, PRESET_DOMAINS[DEFAULT_DOMAIN])


# Handle cases where response structure may vary for Gemini
def _safe_text(resp)-> str:
    """Safely extract text from a Gemini response."""
    if resp.text is not None:
        return resp.text.strip()
    try:
        for candidate in resp.candidates:
            parts= candidate.content.parts
            if parts:
                text="".join(p.text for p in parts if hasattr(p,"text") and p.text)
                if text:
                    return text.strip()
    except Exception:
        pass
    return ""

# Data Structures

@dataclass
class ConversationState:
    turn_count: int=0
    recent_turns: list[dict]= field(default_factory=list)
    WINDOW_SIZE: int=6

# SUpermemory -  Add Conversation Turn
def store_turn(session_id: str, user_message: str, assistant_reply: str, domain_name: str)->dict:
    """Store the conversation turn and associated memories in Supermemory."""
    content = f"user: {user_message}\nassistant: {assistant_reply}"
    resp= memory_client.add(
            content=content,
            container_tag=session_id,
            metadata={"domain":domain_name[:60]},
    )
    return {"id":resp.id, "status": resp.status}

#Supermemory -  Retrieve relevant context
def retrieve_context(session_id: str, user_message: str) -> dict:
    """Retrieve relevant memories from Supermemory based on the current user message."""
    memories= []
    profile_static= []
    profile_dynamic = []
    # 1. Semantic memory search
    try:
        search_resp=memory_client.search.memories(
            q=user_message,
            container_tag=session_id,
            search_mode="memories",
            limit=5,
        )
        for result in (search_resp.results or []):
            text= result.memory or result.chunk or ""
            if text:
                memories.append(text.strip())
    except Exception as e:
        memories= [f"[search error: {e}]"]

    # 2. User profile
    try:
        profile_resp= memory_client.profile(
            container_tag=session_id,
            q=user_message,
        )
        prof = profile_resp.profile
        profile_static= prof.static or []
        profile_dynamic= prof.dynamic or []
    except Exception as e:
        profile_static= [f"[profile error: {e}]"]
    return {
        "memories": memories,
        "profile_static": profile_static,
        "profile_dynamic": profile_dynamic,
    }
    

# Context Injection

MEMORY_SUFFIX = """

IMPORTANT: When you see a "MEMORY CONTEXT" block, treat those facts as established truths the user told you earlier.
Use them to resolve indirect references like "this year", "that city", "the budget I mentioned", etc.
Never ask the user to repeat something already captured in MEMORY CONTEXT.
"""

def build_system_prompt(domain_system: str, context: dict) -> str:
    """
    Returns the system prompt with memory context injected.
    """
    system=domain_system + MEMORY_SUFFIX
    sections= []
    if context["profile_static"]:
        lines= "\n".join(f"- {f}" for f in context["profile_static"])
        sections.append(f"[User Profile - Stable Facts]\n{lines}")

    if context["profile_dynamic"]:
        lines= "\n".join(f"- {f}" for f in context["profile_dynamic"])
        sections.append(f"[User Profile - Recent Activity]\n{lines}")
    
    if context["memories"]:
        lines= "\n".join(f"- {m}" for m in context["memories"])
        sections.append(f"[Relevant Past Context]\n{lines}")

    if sections:
        block = "\n\n".join(sections)
        system += f"\n\n--- MEMORY CONTEXT ---\n{block}\n--- End of MEMORY CONTEXT ---"

    return system


    # Main Chat Function

def chat(user_message: str, state: ConversationState, domain_system: str, session_id: str) -> tuple[str, dict]:
    """
    Process one user turn. Return (assistant_reply, debug_info).
    session_id is used as the Supermemory container tag to store and retrieve memories.
    """
    state.turn_count+=1

    # 1. Retrieve relevant memories + user profile from Supermemory
    context = retrieve_context(session_id, user_message)

    # 2. Build system prompt with memory context injected
    system_prompt= build_system_prompt(domain_system, context)

    # 3. Build gemini history from sliding window
    gemini_history= []
    for msg in state.recent_turns:
        role= "user" if msg["role"]=="user" else "model"
        gemini_history.append(types.Content(
            role=role,
            parts=[types.Part(text=msg["content"])]
        ))
    
    # 4. Call Gemini
    chat_session= client.chats.create(
        model= "gemini-2.5-flash",
        config= types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=4000,
        ),
        history=gemini_history,
    )
    resp= chat_session.send_message(user_message)
    reply= _safe_text(resp)
    if not reply:
        reply = "I'm sorry, I wasn't able to generate a response. Please try rephrasing your question."

    # 5. Store the turn and extracted memories in Supermemory
    store_result={}
    try:
        store_result= store_turn(session_id, user_message, reply, domain_system[:60])
    except Exception as e:
        store_result={"error": str(e)}

    # 6. Update sliding window

    state.recent_turns.append({"role": "user","content": user_message})
    state.recent_turns.append({"role": "assistant", "content": reply})
    if len(state.recent_turns)> state.WINDOW_SIZE*2:
        state.recent_turns=state.recent_turns[-(state.WINDOW_SIZE*2):]

    debug={
        "turn": state.turn_count,
        "store_result": store_result,
        "supermemory_results":len([m for m in context["memories"] if not m.startswith("[")]),
        "memories_injected": context["memories"],
        "profile_static": context["profile_static"],
        "profile_dynamic": context["profile_dynamic"],
        "recent_window_turns": len(state.recent_turns)//2,
    }

    return reply, debug
