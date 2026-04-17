import json
import os
import re
from dataclasses import dataclass, field
from typing import Optional
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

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
        return custom_prompt if custom_prompt.strip() else "You are a helpful assistant."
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
class Memory:
    key: str
    value:str
    raw_quote: str
    turn: int

@dataclass
class ConversationState:
    memories: dict[str, Memory] = field(default_factory=dict)
    turn_count: int=0
    recent_turns: list[dict]= field(default_factory=list)
    WINDOW_SIZE: int=6


# Memory Extractor

EXTRACTION_SYSTEM = """ You are a memory extraction assistant.
Your ONLY job is to read a user message and extract factual entities or preferences they state.

Output STRICT JSON with this schema:
{
    "memories": [
        { "key": "<short_slug>", "value": "<extraction_value>", "raw_quote": "<verbatim user phrase>" }
    ]
}
Keys MUST be short lowercase slugs: "year", "city", "budget", "name", "sport", "product", etc.
Only extract EXPLICITLY stated facts. Do NOT infer.
If nothing extractable, return: {"memories": []}

Examples:
User: "I'm thinking about 2024 as the reference year"
-> {"memories": [{"key":"year", "value":"2024", "raw_quote":"2024 as the reference year"}]}

User: "My name is Arjun and I prefer vegetarian food"
-> {"memories":[{"key":"name","value":"Arjun","raw_quote":"My name is Arjun"},
                {"key":"food_prefernces", "value":"vegetarian","raw_quote":"I prefer vegetarian food"}]}
User: "What is the capital of France?"
-> {"memories": []}
"""

def extract_memories(user_message: str, turn: int)-> list[Memory]:
    """Call Claude to extract structured facts from a single user message."""
    try:
        resp= client.models.generate_content(
            model="gemini-2.5-flash",
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=EXTRACTION_SYSTEM,
                max_output_tokens=500,
            )
        )
        raw= _safe_text(resp)
        raw= re.sub(r"^```json\s*|```$","",raw, flags= re.MULTILINE).strip()
        data= json.loads(raw)
        memories = []
        for m in data.get("memories",[]):
            memories.append(Memory(
                key=m["key"],
                value=m["value"],
                raw_quote=m.get("raw_quote",""),
                turn=turn
            ))
        return memories
    except Exception:
        return []



# Relevance Recall

RECALL_SYSTEM= """You are a memory relevance assistant.
GIven a user question and a json list of stored memories, return only the keys of memories
that are RELEVANT to answer the question correctly.

Output STRICT JSON: {"relevant_keys": ["key1","key2"]}
If none relevant, return: {"relevant_keys":[]}

Be liberal -> include a memory if it MIGHT help resolve a pronoun or indirect refernce
like "this year","that city", "the earlier prefernce", "the budget I mentioned", etc.
"""

def recall_relevant_memories(user_message: str, state: ConversationState) -> list[Memory]:
    """Ask Claude which stored memories are relevant to the current question."""
    if not state.memories:
        return []
    mem_list=[
        {"key": m.key, "value": m.value, "raw_quote": m.raw_quote, "stored_at_turn":m.turn}
        for m in state.memories.values()
    ]
    try:
        prompt= f"User question: {user_message}\n\nStored memories:\n{json.dumps(mem_list)}"
        resp= client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=RECALL_SYSTEM,
                max_output_tokens=200,
            )
        )
        raw= _safe_text(resp)
        raw= re.sub(r"^```json\s*|```$","", raw, flags=re.MULTILINE).strip()
        data= json.loads(raw)
        keys= data.get("relevant_keys",[])
        return [state.memories[k] for k in keys if k in state.memories]
    except Exception:
        return list(state.memories.values())
    

# Context Injection

MEMORY_SUFFIX = """

IMPORTANT: When you see a "MEMORY CONTEXT" block, treat those facts as established truths the user told you earlier.
Use them to resolve indirect references like "this year", "that city", "the budget I mentioned", etc.
Never ask the user to repeat something already captured in MEMORY CONTEXT.
"""

def build_prompt_with_memory(
        user_message: str,
        relevant_memories: list[Memory],
        recent_turns: list[dict],
        domain_system: str,
) -> tuple[str, list[dict]]:
    """
    Returns (system_prompt, messages_list) ready for the Claude API call.
    Memory is injected as a clean block at the top of the system prompt.
    """
    system=domain_system + MEMORY_SUFFIX

    if relevant_memories:
        mem_lines="\n".join(
            f" - {m.key}:{m.value}  (user said: \"{m.raw_quote}\")"
            for m in relevant_memories
        )
        system+= f"\n\n--- MEMORY CONTEXT (facts the user stated earlier) ---\n{mem_lines}\n--- END MEMORY CONTEXT ---"

    messages= list(recent_turns)
    messages.append({"role":"user","content": user_message})
    return system, messages
    
# Main Chat Function

def chat(user_message: str, state: ConversationState, domain_system: str) -> tuple[str, dict]:
    """
    Process one user turn. Return (assistant_reply, debug_info).
    Mutates state in-place.
    domain_system: the system prompt for the active domain.
    """
    state.turn_count+=1

    new_memories=extract_memories(user_message, state.turn_count)
    for m in new_memories:
        state.memories[m.key]=m
    
    relevant= recall_relevant_memories(user_message, state)

    system_prompt, messages= build_prompt_with_memory(
        user_message, relevant, state.recent_turns, domain_system
    )

    gemini_history= []
    for msg in messages[:-1]: #exclude current user message
        role= "user" if msg["role"]=="user" else "model"
        gemini_history.append(types.Content(
            role=role,
            parts=[types.Part(text=msg["content"])]
        ))
    chat_session= client.chats.create(
        model= "gemini-2.5-flash",
        config= types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=1000,
        ),
        history=gemini_history
    )
    resp= chat_session.send_message(user_message)
    reply= _safe_text(resp)

    if not reply:
        reply = "I'm sorry, I wasn't able to generate a response. Please try rephrasing your question."

    state.recent_turns.append({"role": "user","content": user_message})
    state.recent_turns.append({"role": "assistant", "content": reply})
    if len(state.recent_turns)> state.WINDOW_SIZE*2:
        state.recent_turns=state.recent_turns[-(state.WINDOW_SIZE*2):]

    debug={
        "turn": state.turn_count,
        "newly_stored":[{"key":m.key,"value":m.value} for m in new_memories],
        "memories_recalled":[{"key":m.key, "value":m.value} for m in relevant],
        "all_memories":{k: v.value for k, v in state.memories.items()},
        "recent_window_turns": len(state.recent_turns)//2,
    }

    return reply, debug
