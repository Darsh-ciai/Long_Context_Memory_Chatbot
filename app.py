import streamlit as st
from memory_engine import (
    chat, ConversationState,
    PRESET_DOMAINS, DEFAULT_DOMAIN,
    get_domain_system_prompt,
    get_memory_files,
    create_store,
)
from chat_store import (
    create_session, get_all_sessions, get_session,
    get_messages, save_message,
    update_session_title, update_session_domain,
    delete_session,
)

st.set_page_config(page_title="Memory Chatbot PoC", layout="wide")

# ─────────────────────────────────────────────────────────
# Persistent session_state initialisation
#
# Everything that must survive a Streamlit rerun lives here.
# Streamlit reruns the entire script top-to-bottom on every
# interaction, so module-level variables are re-created each
# time. st.session_state is the only safe place for objects
# that must persist within a browser session.
#
#   lm_store    — the InMemoryStore the agent writes to.
#                 A single instance shared across all chat
#                 sessions in this browser tab.
#
#   agent_cache — dict[system_prompt → agent] so agents are
#                 reused across reruns instead of rebuilt on
#                 every message, which would discard their
#                 in-memory checkpointer history.
# ─────────────────────────────────────────────────────────

if "lm_store" not in st.session_state:
    st.session_state.lm_store = create_store()   # InMemoryStore locally, None on LangSmith

if "agent_cache" not in st.session_state:
    st.session_state.agent_cache = {}

if "active_session_id" not in st.session_state:
    st.session_state.active_session_id = None
if "conv_state" not in st.session_state:
    st.session_state.conv_state = None
if "domain_name" not in st.session_state:
    st.session_state.domain_name = DEFAULT_DOMAIN
if "custom_domain_prompt" not in st.session_state:
    st.session_state.custom_domain_prompt = ""


def _load_session(session_id: str):
    """Load an existing session from DB into session state."""
    sess = get_session(session_id)
    if not sess:
        return
    st.session_state.active_session_id = session_id
    st.session_state.domain_name = sess.get("domain", DEFAULT_DOMAIN)
    msgs = get_messages(session_id)
    state = ConversationState()
    for m in msgs:
        state.recent_turns.append({"role": m["role"], "content": m["content"]})
        if m["role"] == "user":
            state.turn_count += 1
    if len(state.recent_turns) > state.WINDOW_SIZE * 2:
        state.recent_turns = state.recent_turns[-(state.WINDOW_SIZE * 2):]
    st.session_state.conv_state = state


def _new_chat():
    """Start a new chat (DB entry created on first message)."""
    st.session_state.active_session_id = None
    st.session_state.conv_state = ConversationState()


# ─────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────
with st.sidebar:
    if st.button("New Chat", use_container_width=True):
        _new_chat()
        st.rerun()
    st.markdown("---")

    # Domain selection
    st.subheader("Domain")
    domain_options = list(PRESET_DOMAINS.keys())
    selected_domain = st.selectbox(
        "Choose Chatbot Domain",
        options=domain_options,
        index=domain_options.index(st.session_state.domain_name)
              if st.session_state.domain_name in domain_options else 0,
        label_visibility="collapsed",
    )
    if selected_domain == "Custom":
        custom_prompt = st.text_area(
            "Describe your domain:",
            value=st.session_state.custom_domain_prompt,
            height=100,
            placeholder="E.g., You are a medical assistant helping doctors with clinical queries...",
        )
        st.session_state.custom_domain_prompt = custom_prompt
    else:
        custom_prompt = ""

    if selected_domain != st.session_state.domain_name:
        st.session_state.domain_name = selected_domain
        if st.session_state.active_session_id:
            update_session_domain(st.session_state.active_session_id, selected_domain)
        st.rerun()
    st.markdown("---")

    # Chat history
    st.subheader("Chat History")
    all_sessions = get_all_sessions()
    if not all_sessions:
        st.caption("No previous chat sessions. Start a new chat!")
    else:
        for sess in all_sessions:
            sid = sess["session_id"]
            title = sess.get("title", "Untitled")
            domain = sess.get("domain", "")
            is_active = sid == st.session_state.active_session_id
            col_btn, col_del = st.columns([5, 1])
            with col_btn:
                label = f"**{title}**" if is_active else title
                if st.button(
                    label,
                    key=f"sess_{sid}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary",
                ):
                    _load_session(sid)
                    st.rerun()
            with col_del:
                if st.button("🗑️", key=f"del_{sid}", help="Delete this chat"):
                    delete_session(sid)
                    if st.session_state.active_session_id == sid:
                        _new_chat()
                    st.rerun()
            st.caption(f"_{domain}_")
    st.markdown("---")

    # Memory Inspector — shows live /memories/ filesystem
    st.subheader("Memory Inspector")
    sid = st.session_state.active_session_id
    if sid:
        memory_files = get_memory_files(st.session_state.lm_store, sid)
        if memory_files and "_error" not in memory_files and "_info" not in memory_files:
            for fname, content in memory_files.items():
                with st.expander(f"📄 {fname}", expanded=False):
                    st.text(content)
        elif "_info" in memory_files:
            st.info(memory_files["_info"])
        elif "_error" in memory_files:
            st.error(memory_files["_error"])
        else:
            st.info("No memories yet. The agent will start writing to /memories/ as you chat.")
    else:
        st.info("Start or open a chat to see memories here.")

    if st.session_state.conv_state:
        st.markdown(f"**Turns:** {st.session_state.conv_state.turn_count}")


# ─────────────────────────────────────────────────────────
# Main Chat Interface
# ─────────────────────────────────────────────────────────
active_domain = st.session_state.domain_name
domain_system = get_domain_system_prompt(active_domain, st.session_state.custom_domain_prompt)

st.title(f"Memory Chatbot — {active_domain}")
st.caption("Powered by **Deep Agents** (LangGraph) for long-term memory · **Google Gemini** for responses")

col_chat, col_debug = st.columns([3, 1])

with col_chat:
    st.subheader("Chat")
    sid = st.session_state.active_session_id
    db_messages = get_messages(sid) if sid else []

    for m in db_messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    placeholder = f"Ask something about {active_domain.lower()}, or reference earlier context..."
    user_input = st.chat_input(placeholder)

    if user_input:
        if st.session_state.conv_state is None:
            st.session_state.conv_state = ConversationState()
        if st.session_state.active_session_id is None:
            new_sid = create_session(active_domain, user_input)
            st.session_state.active_session_id = new_sid
        sid = st.session_state.active_session_id

        with st.chat_message("user"):
            st.markdown(user_input)
        with st.spinner("Thinking..."):
            reply, debug = chat(
                user_message=user_input,
                state=st.session_state.conv_state,
                domain_system=domain_system,
                session_id=sid,
                store=st.session_state.lm_store,        # ← pass the persistent store
                agent_cache=st.session_state.agent_cache,  # ← pass the persistent cache
            )
        with st.chat_message("assistant"):
            st.markdown(reply)

        save_message(sid, "user", user_input, None)
        save_message(sid, "assistant", reply, debug)

        all_msgs = get_messages(sid)
        if len(all_msgs) == 2:
            update_session_title(sid, user_input)
        st.rerun()


# ─────────────────────────────────────────────────────────
# Debug Panel
# ─────────────────────────────────────────────────────────
with col_debug:
    st.subheader("Last Turn Debug")

    sid = st.session_state.active_session_id
    last_dbg = None
    if sid:
        for m in reversed(get_messages(sid)):
            if m["role"] == "assistant" and m.get("debug") and "turn" in m.get("debug", {}):
                last_dbg = m["debug"]
                break

    if last_dbg:
        st.markdown(f"**Turn:** {last_dbg.get('turn', '-')}")
        st.markdown(f"**Window turns:** {last_dbg.get('recent_window_turns', 0)}")

        # Memory filesystem snapshot
        st.markdown("---")
        st.markdown("**📂 /memories/ filesystem**")
        memory_files = last_dbg.get("memory_files", {})
        file_count = last_dbg.get("memory_file_count", 0)

        if file_count == 0:
            st.caption("_(no files written yet)_")
        elif "_error" in memory_files:
            st.error(memory_files["_error"])
        elif "_info" in memory_files:
            st.info(memory_files["_info"])
        else:
            st.caption(f"{file_count} file(s) in persistent memory")
            for fname, content in memory_files.items():
                with st.expander(f"📄 {fname}", expanded=True):
                    st.text(content[:400] + ("…" if len(content) > 400 else ""))

        st.markdown("---")
        st.markdown("**Memory backend:** Deep Agents / LangGraph Store")
        st.caption(
            "The agent autonomously reads and writes `/memories/*.md` files. "
            "Each file persists across all sessions for this user."
        )
    else:
        st.info("Debug info appears here after the first message.")