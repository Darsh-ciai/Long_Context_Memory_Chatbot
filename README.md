# Long-Context Memory Chatbot PoC
## Domain

User-configurable at runtime. Preset options: **Finance & Market Analysis, Travel Planning, Sports Analysis, Education & Tutoring, E-Commerce & Shopping**, plus a free-text **Custom** mode. Domain is injected as the LLM system prompt and stored per chat session.

* * *
## Memory Approach

The system uses **Supermemory AI** as the managed memory layer, combined with a local sliding window for short-range coherence.

### Layer 1 — Supermemory AI (Long-Term, Cross-Turn Memory)

After every completed exchange, the full turn is sent to [Supermemory](https://supermemory.ai/) via `client.add()`. Supermemory internally handles:

- **Automatic fact extraction** — entities, preferences, dates, names, constraints
- **User profile building**— maintains two sub-profiles per session:
  - `profile.static` → stable long-term facts ("User is studying transformer architecture")
  - `profile.dynamic` → recent activity ("Currently preparing for a RAG startup interview")
- **Contradiction handling** — if a user corrects a fact, Supermemory updates it
- **Semantic indexing** — all content is embedded and stored for vector retrieval

Each chat session uses its `session_id` as the `container_tag`, keeping memory fully isolated per conversation.

### Layer 2 — Short-Term Sliding Window

The last 6 turns (3 exchanges) are kept in-memory as `recent_turns[]` and passed directly to Gemini as conversation history. This handles pronouns and local coherence within recent turns without any retrieval overhead.

* * *

## Why This Is Better Than the Original 3-LLM-Call Approach

| Approach | LLM calls/turn | Recall after 20 turns | Profile building | Latency |
| --- | --- | --- | --- | --- |
| Original (manual extract + recall) | 3 | ✅ manual key-value store | ❌ none | ~3–5s |
| **Supermemory (current)** | **1** | ✅ semantic vector search | ✅ automatic | **~1–2s** |

Additional advantages:

- **No extraction prompt engineering** — Supermemory handles extraction internally, state-of-the-art on LongMemEval and LoCoMo benchmarks
- **Semantic recall** — retrieves by meaning, not exact key match; handles paraphrases and indirect references naturally
- **User profile** — automatically maintained, no manual aggregation needed
- **Cross-session capable** — same `container_tag` across sessions = persistent memory (production-ready)

* * *

## How Recall Is Handled

```
User message
     │
     ├──► [Supermemory search.memories()]  →  top-5 semantically relevant past exchanges
     ├──► [Supermemory profile()]          →  static facts + recent activity
     │
     └──► [Gemini chat call]
              system: DOMAIN_PROMPT + MEMORY CONTEXT (injected)
              messages: recent_turns[-6:] + current user message
              → assistant reply
     │
     └──► [Supermemory add()]  →  stores completed exchange for future turns
```

The injected MEMORY CONTEXT block looks like:

```
--- MEMORY CONTEXT ---
[User Profile — Stable Facts]
  • Studying Attention Is All You Need (Vaswani et al., 2017)
  • Beginner-to-intermediate level, struggles with self-attention math

[User Profile — Recent Activity]
  • Preparing for ML interview at a RAG startup

[Relevant Past Context]
  • user: My target deadline is 3 weeks, 2 hours per day
--- END MEMORY CONTEXT ---
```

* * *
## Feature: Chat History with TinyDB (NoSQL Persistence)

### Why TinyDB

TinyDB is a pure-Python, zero-setup, file-based NoSQL database. It requires no server, no configuration, and no external dependencies beyond a pip install. All data is stored in a single local `chats.json` file. This was chosen over SQLite (relational, requires schema) or Redis (requires a running server) because it matches the PoC's need for simple, document-oriented storage with no infrastructure overhead.

### Schema

Two TinyDB tables:

**`sessions` table** — one document per chat conversation:

json

```json
{
  "session_id": "uuid4",
  "title":      "First 40 chars of opening message…",
  "domain":     "Finance & Market Analysis",
  "created_at": "2024-01-01T10:00:00",
  "updated_at": "2024-01-01T10:05:00"
}
```

**`messages` table** — one document per message:

json

```json
{
  "session_id": "uuid4",
  "role":       "assistant",
  "content":    "Here is your analysis…",
  "debug":      { "turn": 3, "profile_static": [...], ... },
  "timestamp":  "2024-01-01T10:05:00"
}
```

### ChatGPT-Style Sidebar

The sidebar renders all past sessions as clickable buttons. The active session is highlighted. Each session shows its auto-generated title and domain label. A delete button (🗑) appears next to each session.

* * *

## Feature: User-Configurable Domain

### Problem

The original implementation had the chatbot persona hardcoded as a finance assistant in the system prompt. Changing the domain required editing source code.

### Solution

The domain is now a runtime setting controlled from the sidebar. It is stored per session in TinyDB so loading an old chat restores its original domain.

### Preset Domains

| Domain | System Prompt Focus |
| --- | --- |
| Finance & Market Analysis | Economic trends, investments, financial data |
| Travel Planning | Trip planning, destinations, budgets, itineraries |
| Sports Analysis | Match results, player stats, team performance |
| Education & Tutoring | Concepts, problem solving, exam preparation |
| E-Commerce & Shopping | Product comparison, deals, specifications |
| Custom | User provides their own free-text system prompt |

### How It Works

- A `selectbox` in the sidebar lets the user pick any preset domain
- Selecting **Custom** reveals a `text_area` where the user types their own domain description — this becomes the full system prompt
- The selected domain is passed as `domain_system` into `chat()` and `build_system_prompt()` on every turn
- Changing domain mid-session takes effect immediately on the next message and updates the session record in TinyDB
- The Supermemory `container_tag` remains the `session_id` regardless of domain — memories are domain-agnostic

* * *

## Limitations and Trade-Offs

### Memory Availability on Turn 1

Supermemory is queried before the turn is stored, so turn 1 retrieves nothing (empty store). From turn 2 onward, all prior context is searchable. This is by design — there is nothing to retrieve before the first message.

### Asynchronous Indexing

`client.add()` returns `status: queued` immediately. Supermemory processes and indexes content asynchronously, so very rapid successive messages may not yet be retrievable. In practice this is imperceptible at human conversation speed.

### Network Dependency

Unlike the original in-process key-value store, Supermemory requires two outbound API calls per turn (search + profile). A network failure gracefully degrades — errors are caught and the bot still responds using the sliding window alone.

### Free Tier Limits

Supermemory's free tier has rate limits. For a demo or PoC this is sufficient; production use requires a paid plan.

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
Add GEMINI_API_KEY and SUPERMEMORY_API_KEY to .env
streamlit run app.py
```

* * *

Next Steps
----------

My next goal is to analyze the repository of Supermemory.ai to understand how their memory system is designed and implemented. Based on this analysis, I plan to explore a more secure approach by replicating or adapting their memory mechanism while avoiding reliance on their cloud database.

Research enterprise-grade approaches for chat/thread persistence and scalability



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

### 17 April 2026

```
Added the feature to change the domain of the chatbot
Used TinyDB NoSQL database that stores everything locally for saving chat history
Optimized the approach from 3-layer memory architecture to Supermemory.ai

```
### Example Scenario

![1](example_scenario/1.png)
![2](example_scenario/2.png)
![3](example_scenario/3.png)
![4](example_scenario/4.png)
![5](example_scenario/5.png)
![6](example_scenario/6.png)
![7](example_scenario/7.png)
![8](example_scenario/8.png)
![9](example_scenario/9.png)
![10](example_scenario/10.png)
![11](example_scenario/11.png)
![12](example_scenario/12.png)
![13](example_scenario/13.png)
![14](example_scenario/14.png)
![15](example_scenario/15.png)
![16](example_scenario/16.png)
![17](example_scenario/17.png)
![18](example_scenario/18.png)
![19](example_scenario/19.png)
![20](example_scenario/20.png)
![21](example_scenario/21.png)
![22](example_scenario/22.png)
![23](example_scenario/23.png)