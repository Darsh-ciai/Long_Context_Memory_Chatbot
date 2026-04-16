# Long-Context Memory Chatbot PoC
Domain
------

**Finance / Market Analysis** — the bot helps users analyze economic trends, compare years, discuss investment sectors, and understand financial data.

* * *

Memory Approach
---------------

The system uses a **three-layer architecture** rather than a plain sliding window:

### Layer 1 — Long-Term Memory Store (`MemoryStore`)

A session-scoped key-value dictionary that maps semantic slugs to `Memory` objects. Each `Memory` stores:

*   `key`: a short slug like `year`, `city`, `budget`, `sector`
*   `value`: the extracted fact like `2024`, `Paris`, `$5000`, `AI and semiconductors`
*   `raw_quote`: the verbatim user phrase that triggered extraction
*   `turn`: which conversation turn produced this memory

This store **persists for the entire session** regardless of how many turns pass.

### Layer 2 — Short-Term Sliding Window (`TurnBuffer`)

The last N full exchanges (default: 6 turns = 3 user+assistant pairs) are kept verbatim as `messages[]` for the main LLM call. This provides local coherence — pronouns and short-range context within recent turns work naturally.

### Layer 3 — Memory Extraction + Recall Pipeline

Every user turn runs two lightweight Gemini 2.5 flash calls before the main answer:

1.  **Extractor** — sends the user message to Gemini with a strict JSON schema prompt. Gemini extracts any new entities/preferences stated. These are merged into the MemoryStore.
2.  **Recaller** — sends the user message + full MemoryStore contents to Gemini, which returns only the keys that are relevant to resolve indirect references in the query.
3.  **Context Injection** — the recalled memories are formatted into a `MEMORY CONTEXT` block appended to the system prompt of the main chat call. This cleanly separates memory from conversation history.

* * *

Why This Is Better Than Plain Short-Term Context
------------------------------------------------


|Approach           |Recall after 20 turns  |Handles "this year"    |Token cost             |
|-------------------|-----------------------|-----------------------|-----------------------|
|Full history window|✅ but grows unboundedly|✅                      |O(N) and expensive     |
|Sliding window only|❌ early facts dropped  |❌ after window eviction|O(window)              |
|This PoC (hybrid)  |✅ via MemoryStore      |✅ via recall pipeline  |O(window + small facts)|


Key advantages:

*   **Durability**: facts stated in turn 1 are available in turn 50 without paying for the full history
*   **Explainability**: the Memory Inspector panel shows exactly what was stored and recalled
*   **Selective injection**: only _relevant_ memories are injected per turn — no prompt bloat
*   **Overwrite semantics**: if the user corrects a fact ("actually I meant 2023"), the store updates

* * *

How Recall Is Handled
---------------------

```
User message
     │
     ├──► [Extractor LLM call]  →  new Memory objects → MemoryStore
     │
     ├──► [Recaller LLM call]   →  relevant Memory keys → filtered list
     │
     └──► [Main Chat LLM call]
              system: BASE_PROMPT + MEMORY CONTEXT (injected)
              messages: recent_turns[-N:] + current user message
              → assistant reply
```


The MEMORY CONTEXT block looks like:

```
--- MEMORY CONTEXT (facts the user stated earlier) ---
  - year: 2024  (user said: "2024 as the reference year")
  - sector: AI and semiconductors  (user said: "My investment focus is on AI and semiconductors")
--- END MEMORY CONTEXT ---
```


The main LLM is instructed to treat this block as established truth and use it to resolve any indirect references in the question.

* * *

Limitations and Trade-Offs
--------------------------

### Latency

Each user turn makes **3 LLM calls** (extract, recall, answer). In practice:

*   Extractor and Recaller use `max_tokens=500` and `max_tokens=200` respectively — they're fast
*   Total overhead is very less

### Extraction Accuracy

The extractor depends on Gemini correctly identifying extractable facts.

*   It will miss implicit preferences ("I like that kind of stock" with no prior context)
*   It won't extract numeric relationships ("twice my earlier budget")
*   **Mitigation**: prompt engineering and few-shot examples in `EXTRACTION_SYSTEM`

### Key Collisions

If the user mentions "year" in two different contexts (calendar year vs fiscal year), the later value overwrites the earlier one. The store uses the most recent value per key.

*   **Mitigation**: could use namespaced keys or a list-valued store; not needed for PoC scope


### Token Budget

Very long sessions with many distinct facts will grow the MemoryStore. If all memories are recalled simultaneously, the injected block grows.

*   **Mitigation**: the Recaller filters to only relevant keys; could also cap by recency or frequency

* * *

File Structure
--------------

```
Long_Context_Memory_Chatbot/
├── app.py              # Streamlit UI (chat interface + memory inspector + debug panel)
├── memory_engine.py    # All memory logic (extractor, recaller, store, chat function)
├── requirements.txt    # google-genai, streamlit, dotenv
├── README.md
└── .env                #GEMINI_API_KEY
```


* * *

Running the App
---------------

bash

```
pip install -r requirements.txt
Add GEMINI_API_KEY to .env
streamlit run app.py
```

* * *

Next Steps
----------

Implement thread-based chat storage using a NoSQL database


Research enterprise-grade approaches for chat/thread persistence and scalability


Update and adapt the chatbot to a new domain


Set up and manage separate branches for different features (feature-based branching strategy)



* * *

Date-Wise Daily Log
-------------------

### 15 April 2026

```
Finalized the system architecture and memory design
Developed the frontend using Streamlit
```

### 16 April 2026

```
Built the Python backend
Migrated APIs from Anthropic to Gemini
Updated the codebase to align with Gemini’s response format
Uploaded the project to GitHub
```