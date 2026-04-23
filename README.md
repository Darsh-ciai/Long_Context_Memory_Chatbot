
---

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

## Memory Architecture (Updated)

This system **no longer uses Supermemory**.
Instead, it implements a **filesystem-style persistent memory layer** using:

* **DeepAgents**
* **LangGraph memory + checkpointing**
* **SQLite (local) OR LangSmith (cloud)**

### Core Idea

The agent operates with a **virtual filesystem**:

| Path          | Purpose                                        | Persistence  |
| ------------- | ---------------------------------------------- | ------------ |
| `/memories/`  | User knowledge (profile, preferences, context) | ✅ Persistent |
| `/skills/`    | Learned reusable procedures                    | ✅ Persistent |
| `/workspace/` | Temporary scratch space                        | ❌ Ephemeral  |

---

## Memory Backends

### 1. Persistent Memory

#### Option A — LangSmith (Recommended for Production)

* Automatically provisions storage
* Namespace handled internally: `(assistant_id, "filesystem")`
* Cross-thread + cross-session memory
* No manual database setup

Enabled when:

```
LANGSMITH_API_KEY is set
```

#### Option B — Local SQLite (Default)

* Uses:

  * `SqliteStore` (long-term memory)
  * `SqliteSaver` (checkpointing)
* Stored in:

```
memories.db
```

* Shared namespace:

```
("chatbot", "filesystem")
```

This ensures **all sessions share the same persistent memory**.

---

### 2. Short-Term Memory

* Managed via **LangGraph checkpointer (`MemorySaver`)**
* Maintains conversation continuity within a thread
* Works alongside persistent memory

---

## Memory Behavior (Agent-Driven)

Unlike retrieval-based systems, **the agent actively manages memory**.

### On EVERY turn, the agent:

1. Lists memory files:

   ```
   ls /memories/
   ```

2. Reads relevant files:

   ```
   read_file /memories/profile.md
   ```

3. Updates memory immediately after responding

---

### Memory File Structure

#### `/memories/profile.md`

Stable user facts:

* Name
* Job
* Goals
* Location
* Long-term attributes

#### `/memories/preferences.md`

User preferences:

* Interests
* Likes/dislikes
* Favorite topics/products/sports

#### `/memories/context.md`

Short-to-mid term context:

* Current tasks
* Ongoing discussions
* Active goals

---

### Key Design Principle

> “Write memory proactively, not reactively.”

* No separate extraction step
* No embedding/vector search
* No retrieval pipeline

The **LLM itself decides what to store and update**

---

## Why This Is Better Than the Previous Supermemory Approach

| Feature         | Supermemory (Old)    | DeepAgents FS Memory (Current) |
| --------------- | -------------------- | ------------------------------ |
| Architecture    | Retrieval-based      | Agent-managed filesystem       |
| Memory Writes   | Automatic extraction | Explicit, controlled writes    |
| Transparency    | Opaque               | Fully inspectable files        |
| Latency         | Network-dependent    | Local-first (SQLite)           |
| Offline Support | ❌                    | ✅                              |
| Control         | Limited              | Full control                   |
| Vendor Lock-in  | High                 | None                           |

---

## System Prompt (Memory-Aware)

Each domain prompt is extended with a **memory instruction block**:

* Forces agent to:

  * Read memory before answering
  * Write memory after every turn
* Prevents:

  * Re-asking known facts
  * Memory loss across sessions

---

## Conversation Flow

```
User message
    │
    ├──► Build system prompt (DOMAIN + MEMORY RULES)
    │
    ├──► Agent (DeepAgents)
    │       ├── Reads /memories/*
    │       ├── Uses /workspace/*
    │       ├── Updates /memories/*
    │
    ├──► LangGraph Checkpointer
    │       └── Maintains thread continuity
    │
    └──► Response returned to user
```

---

## Feature: Chat History with TinyDB

### Why TinyDB

* Lightweight, file-based NoSQL DB
* No setup required
* Stores UI/session metadata only (NOT memory)

---

## Feature: User-Configurable Domain

### How It Works

* Sidebar dropdown → selects domain
* Stored per session in TinyDB
* Injected into system prompt each turn
* Changing domain mid-session:

  * Takes effect immediately
  * Does NOT reset memory

---

## Debug Panel (New)

You can inspect memory in real time:

* Lists all `/memories/*` files
* Shows contents
* Displays:

  * Turn count
  * Memory file count
  * Storage backend (LangSmith vs SQLite)

---

## Limitations & Trade-Offs

### 1. LLM-Controlled Memory Quality

* Memory depends on model behavior
* Possible issues:

  * Overwriting useful info
  * Storing redundant data

---

### 2. No Semantic Search

* No embeddings / vector DB
* Retrieval = file read, not similarity search

---

### 3. Shared Memory Namespace (Local Mode)

* All sessions share:

  ```
  ("chatbot", "filesystem")
  ```
* Not isolated unless customized

---

## File Structure

```
Long_Context_Memory_Chatbot/
├── app.py
├── memory_engine.py
├── memories.db          # Local persistent memory (SQLite)
├── requirements.txt
├── README.md
└── .env
```

---

## Running the App

```bash
pip install -r requirements.txt
```

Add to `.env`:

```
GEMINI_API_KEY=your_key
# Optional:
LANGSMITH_API_KEY=your_key
```

Run:

```bash
streamlit run app.py
```

---

## Next Steps
* Introduce **hybrid retrieval (FS + vector search)**
* Upgrade database to PostgreSQL+pgvector or any other database suitable for production
* Implement **memory compaction / summarization**

---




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
