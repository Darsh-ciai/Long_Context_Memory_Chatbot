import streamlit as st
from memory_engine import (
    chat, ConversationState,
    PRESET_DOMAINS, DEFAULT_DOMAIN,
    get_domain_system_prompt,
)
from chat_store import (
    create_session, get_all_sessions, get_session,
    get_messages, save_message,
    update_session_title, update_session_domain,
    delete_session,
)


st.set_page_config(
    page_title="Memory Chatbot PoC",
    layout="wide"
)

# Session State
if "active_session_id" not in st.session_state:
    st.session_state.active_session_id= None
if "conv_state" not in st.session_state:
    st.session_state.conv_state= ConversationState()
if "domain_name" not in st.session_state:
    st.session_state.domain_name= DEFAULT_DOMAIN
if "custom_domain_prompt" not in st.session_state:
    st.session_state.custom_domain_prompt= ""

def _load_session(session_id: str):
    """Load an existing session from DB into  session state."""
    sess= get_session(session_id)
    if not sess:
        return
    st.session_state.active_session_id= session_id
    st.session_state.domain_name= sess.get("domain", DEFAULT_DOMAIN)
    # Rebuild conversation state from stored messages
    msgs = get_messages(session_id)
    state= ConversationState()
    for m in msgs:
        state.recent_turns.append({"role": m["role"], "content": m["content"]})
        state.turn_count+=1 if m["role"]=="user" else 0
    # Trim to window
    if len(state.recent_turns)> state.WINDOW_SIZE*2:
        state.recent_turns= state.recent_turns[-(state.WINDOW_SIZE*2):]
    st.session_state.conv_state= state

def _new_chat():
    """Start a new chat (no DB entry yet - created on first message send)."""
    st.session_state.active_session_id= None
    st.session_state.conv_state= ConversationState()

# Sidebar - Memory Inspector

with st.sidebar:

    # New Chat button
    if st.button("New Chat", use_container_width=True):
        _new_chat()
        st.rerun()
    st.markdown("---")

    # Domain Selection
    st.subheader("Domain")
    domain_options= list(PRESET_DOMAINS.keys())
    selected_domain= st.selectbox(
        "Choose Chatbot Domain",
        options= domain_options,
        index= domain_options.index(st.session_state.domain_name) if st.session_state.domain_name in domain_options else 0,
        label_visibility="collapsed",
    )

    if selected_domain == "Custom":
        custom_prompt= st.text_area(
            "Enter custom system prompt for the chatbot:",
            value= st.session_state.custom_domain_prompt,
            height=100,
            placeholder="E.g., You are a medical assistant helping doctors with clinical quesries...",
        )
        st.session_state.custom_domain_prompt= custom_prompt
    else:
        custom_prompt= ""

    if selected_domain != st.session_state.domain_name:
        st.session_state.domain_name= selected_domain
        if st.session_state.active_session_id:
            update_session_domain(st.session_state.active_session_id, selected_domain)
        st.rerun()
    st.markdown("---")

    # Chat History
    st.subheader("Chat History")
    all_sessions= get_all_sessions()

    if not all_sessions:
        st.caption("No previous chat sessions. Start a new chat!")
    else:
        for sess in all_sessions:
            sid=sess["session_id"]
            title= sess.get("title", "Untitled")
            domain = sess.get("domain", "")
            is_active= sid == st.session_state.active_session_id

            col_btn, col_del= st.columns([5, 1])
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

    # Memory Inspector
    st.subheader("Memory Inspector")
    state =  st.session_state.conv_state
    if state and state.memories:
        for key, mem in state.memories.items():
            st.markdown(f"**`{key}`** -> `{mem.value}`") 
            st.caption(f'_"{mem.raw_quote}"_ (turn {mem.turn})')
            st.divider()
    else:
        st.info("No memories stored yet. Start chatting!")
    
    if state:
        st.markdown(f"**Turn count:** {state.turn_count}")
        st.markdown(f"**Window size:**{len(state.recent_turns)//2} turns")


# Main Chat Interface

active_domain= st.session_state.domain_name
domain_system= get_domain_system_prompt(active_domain, st.session_state.custom_domain_prompt)

st.title(f" Memory Chatbot - {active_domain} Domain")
st.caption(
    "Chat with the bot. It will remember facts you mention and recall them later, even after many unrelated messages."
    f"Current domain: **{active_domain}**. You can change the domain or customize the system prompt from the sidebar."
)

col_chat, col_debug = st.columns([3,1])
with col_chat:
    st.subheader("Chat")

    # Load messages from DB if we have an active session
    sid = st.session_state.active_session_id
    db_messages= get_messages(sid) if sid else []

    # Render Chat History
    for m in db_messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    placeholder = f"Ask something about {active_domain.lower()}, or reference earlier context..."
    user_input = st.chat_input(placeholder)
    if user_input:
        if st.session_state.conv_state is None:
            st.session_state.conv_state= ConversationState()
        if st.session_state.active_session_id is None:
            new_sid= create_session(active_domain, user_input)
            st.session_state.active_session_id= new_sid
        sid = st.session_state.active_session_id

        with st.chat_message("user"):
            st.markdown(user_input)
        with st.spinner("Thinking..."):
            reply, debug= chat(user_input, st.session_state.conv_state, domain_system)
        with st.chat_message("assistant"):
            st.markdown(reply)
        save_message(sid, "user", user_input, {})
        save_message(sid, "assistant", reply, debug)

        all_msgs= get_messages(sid)
        if len(all_msgs) == 2:
            update_session_title(sid, user_input)
        st.rerun()


# Debug Panel

with col_debug:
    st.subheader("Last Turn Debug")

    sid = st.session_state.active_session_id
    last_debug= None
    if sid:
        all_msgs= get_messages(sid)
        for m in reversed(all_msgs):
            if m["role"] == "assistant" and m.get("debug"):
                last_debug= m["debug"]
                break
    if last_debug:
        st.markdown(f"**Turn:** {last_debug.get('turn', '-')}")

        st.markdown("**Newly Stored:**")
        if last_debug.get("newly_stored"):
            for m in last_debug["newly_stored"]:
                st.success(f"`{m['key']}`=`{m['value']}`")
        else:
            st.caption("_(none this turn)_")
        st.markdown("**Memories Recalled/Injected:**")
        if last_debug.get("memories_recalled"):
            for m in last_debug["memories_recalled"]:
                st.info(f"`{m['key']}`= `{m['value']}`")
        else:
            st.caption("_(none needed)_")
        st.markdown("**All Memories:**")
        if last_debug.get("all_memories"):
            st.json(last_debug["all_memories"])
        else:
            st.caption("_(empty)_")
        st.markdown(f"**Window:** {last_debug.get('recent_window_turns', 0)} turns")
    else:
        st.info("Debug info appears here after the first message.")