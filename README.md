
# Long-Context Memory Chatbot PoC

## Domain

User-configurable at runtime. Preset options:

* **Finance & Market Analysis**
* **Travel Planning**
* **Sports Analysis**
* **Education & Tutoring**
* **E-Commerce & Shopping**
* **Custom** (free-text system prompt)

The selected domain is injected into the system prompt on every turn and persisted per session.

---

## Memory Architecture

This system implements a **filesystem-style persistent memory layer** using:

* **DeepAgents** (`>= 0.5.3`)
* **LangGraph** (`>= 1.1.9`) — store, checkpointing, and agent runtime
* **InMemoryStore (local)** or **LangSmith platform store (cloud)**

### Core Idea

The agent operates with a **virtual filesystem** backed by a LangGraph store:

| Path          | Purpose                                        | Persistence   |
| ------------- | ---------------------------------------------- | ------------- |
| `/memories/`  | User knowledge (profile, preferences, context) | ✅ Persistent  |
| `/skills/`    | Learned reusable procedures                    | ✅ Persistent  |
| `/workspace/` | Temporary scratch space                        | ❌ Ephemeral   |

Persistence is handled by a `CompositeBackend` that routes each path prefix to the correct backend:

```python
_backend = CompositeBackend(
    default=StateBackend(),          # /workspace/* — ephemeral
    routes={
        "/memories/": StoreBackend(namespace=lambda rt: ("chatbot", "filesystem")),
        "/skills/":   StoreBackend(namespace=lambda rt: ("chatbot", "filesystem")),
    },
)
```

`StateBackend` and `StoreBackend` are constructed as **direct instances** (no runtime argument) as required by DeepAgents `>= 0.5.0`. Both resolve their execution context internally via LangGraph's `get_config()` / `get_store()` helpers.

---

## Memory Backends

### Option A — LangSmith

Enabled when `LANGSMITH_API_KEY` is set in `.env`.

* Platform auto-provisions a durable store
* `store=` is **omitted** from `create_deep_agent` — LangSmith injects it
* Cross-thread, cross-session persistence
* No local database setup required

### Option B — Local InMemoryStore (Default)

Used when `LANGSMITH_API_KEY` is not set.

* A single `InMemoryStore()` instance is created via `create_store()` in `memory_engine.py`
* Passed explicitly to `create_deep_agent(store=...)` and to `get_memory_files(store)`
* Namespace: `("chatbot", "filesystem")` — all threads share the same memory pool
* **Memory is lost on process restart** — swap `InMemoryStore` for a persistent LangGraph store (e.g. `SqliteStore`, `RedisStore`) if durability is required without LangSmith

---

## Short-Term Memory (Checkpointer)

* Managed by `MemorySaver` — a LangGraph checkpointer
* Keeps conversation continuity within a thread (session)
* Stored at module level in `memory_engine.py` — safe to share across reruns because it holds no mutable data, only configuration
* Each chat session gets its own `thread_id` so conversations are isolated

---

## Memory Behavior (Agent-Driven)

The agent actively manages its own memory using built-in DeepAgents filesystem tools: `ls`, `read_file`, `write_file`, `edit_file`.

### On every turn, the agent:

1. Lists existing memory files:
   ```
   ls /memories/
   ```

2. Reads relevant files:
   ```
   read_file /memories/profile.md
   read_file /memories/preferences.md
   read_file /memories/context.md
   ```

3. Writes or updates files if the new information is stable, reusable, or non-trivial — checking for duplicates before writing

4. Replies to the user in plain conversational text

---

## Memory File Structure

### `/memories/profile.md`
Stable user facts: name, age, job, salary, location, goals

### `/memories/preferences.md`
User preferences: interests, likes/dislikes, hobbies, travel destinations, sports, food, topics

### `/memories/context.md`
Short-to-mid term context: current tasks, ongoing discussions, active goals

---

## Write Discipline

The agent only writes to memory if the information is:

* **Stable** — unlikely to change (name, job, salary)
* **Reusable** — preferences or interests that apply across conversations
* **Non-trivial** — not one-off small talk

Before writing, the agent reads the existing file to avoid duplicates and updates in place if information has changed.

---

## Conversation Flow

```
User message
    │
    ├──► Build system prompt (DOMAIN + MEMORY RULES)
    │
    ├──► Agent (DeepAgents + Gemini 2.5 Flash)
    │       ├── ls /memories/
    │       ├── read_file relevant files
    │       ├── write_file / edit_file if needed
    │       └── Reply to user
    │
    ├──► LangGraph Checkpointer (MemorySaver)
    │       └── Maintains thread continuity within session
    │
    ├──► LangGraph Store (InMemoryStore / LangSmith)
    │       └── Persists /memories/* and /skills/* across sessions
    │
    └──► Response returned to user
```

---


## Feature: Chat History with TinyDB

* Lightweight, file-based NoSQL database
* No setup required
* Stores UI/session metadata only (titles, domains, message history for display)
* **Not** used for agent memory — that lives entirely in the LangGraph store

---

## Feature: User-Configurable Domain

* Sidebar dropdown selects domain
* Stored per session in TinyDB
* Injected into system prompt each turn
* Changing domain mid-session takes effect immediately and does not reset memory
* Each domain gets its own agent instance in `agent_cache`, keyed by its compiled system prompt

---

## Debug Panel

Inspect memory in real time from the sidebar or the right-hand debug column:

* Lists all `/memories/*` files and their contents
* Displays turn count and memory file count
* Shows storage backend status (`inmemory_local` vs `langsmith`)
* Memory is read directly from `st.session_state.lm_store` via `store.search(("chatbot", "filesystem"))`

---


## Limitations & Trade-Offs

### 1. InMemoryStore is not durable
Memory is lost on process restart. For persistent local storage, replace `InMemoryStore()` in `create_store()` with a persistent LangGraph store. The rest of the code requires no changes.

### 2. No semantic search
No embeddings or vector DB. Retrieval is a direct file read, not similarity search.

### 3. Shared memory namespace (local mode)
All sessions share `("chatbot", "filesystem")`. Memory is not isolated per user unless the namespace is scoped to a user ID.

---

## File Structure

```
Long_Context_Memory_Chatbot/
├── app.py               # Streamlit UI — owns store and agent_cache in session_state
├── memory_engine.py     # Agent logic, backend config, store factory, chat function
├── chat_store.py        # TinyDB chat history (UI metadata only)
├── requirements.txt
├── README.md
└── .env
```

> `memories.db` is no longer created. Local memory lives in `InMemoryStore` (in-process, in `st.session_state`) and is not written to disk unless you swap in a persistent store.

---

## Running the App

```bash
pip install -r requirements.txt
```

Add to `.env`:

```
GEMINI_API_KEY=your_key
# Optional — enables LangSmith platform store:
LANGSMITH_API_KEY=your_key
```

Run:

```bash
streamlit run app.py
```

---

## Next Steps

* Swap `InMemoryStore` for `PostgresStore` or `RedisStore` for durable local persistence
* Introduce **hybrid retrieval (filesystem + vector search)**
* Implement **memory compaction / summarization** for `context.md`

---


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

### 20 April 2026

```
Studied about Supermemory and went through the repository
Went through CIAI Azure architecture
Started exploring Deep Agents by LangChain
```
### 21 April 2026

```
Read the docs of Deep Agents
Went through the codebase and looked for the impe
```
### 22 April 2026

```
Went through the whole codebase and understood the memory approach
Looked for the approach to integrate into my chatbot's memory instead of Supermemory.ai
```
### 23 April 2026

```
Implemented Deep Agents basic memory(long-term + short-term) for my chatbot
Still optimizations like semantic search, structuring memories are needed for better performance
```

### 24 April 2026
```
Replaced SqliteStore with InMemoryStore (LangGraph-native, DeepAgents-aligned)
```