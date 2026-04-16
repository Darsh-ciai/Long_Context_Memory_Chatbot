import streamlit as st
from memory_engine import chat, ConversationState

st.set_page_config(
    page_title="Memory Chatbot PoC",
    layout="wide"
)

st.title("Long-Context Memory Chatbot - Finance Domain")
st.caption(
    "This PoC demonstrates durable memory: facts mentioned early in the conversation "
    "are retained and recalled even after many unrelated turns."
)

# Session State
if "conv_state" not in st.session_state:
    st.session_state.conv_state= ConversationState()
if "chat_history" not in st.session_state:
    st.session_state.chat_history= []



# Sidebar - Memory Inspector

with st.sidebar:
    st.header("Memory Inspector")
    st.markdown("Live view of what the bot has remembered from this session")

    state: ConversationState=st.session_state.conv_state
    if state.memories:
        for key, mem in state.memories.items():
            st.markdown(f"**`{key}`** -> `{mem.value}`") 
            st.caption(f"_User said: \"{mem.raw_quote}\"_ (turn {mem.turn})")
            st.divider()

    else:
        st.info("No memories stored yet. Start chatting!")

    st.markdown("---")
    st.markdown(f"**Turn count:** {state.turn_count}")
    st.markdown(f"**Recent window size:**{len(state.recent_turns)//2} turns")

    if st.button("Reset Conversation"):
        st.session_state.conv_state = ConversationState()
        st.session_state.chat_history = []
        st.rerun()

    st.markdown("---")
    st.header(" Demo Script")
    st.markdown("""
Try this sequence to test memory recall:
1. `"I want to analyze year 2024 for this demo"`
2. `"My investment docus is on AI and semoconductors"`
3. `"What is GDP?"`
4. `"Tell me about inflation trends"`
5. `"How did the stock market perform?"`
6. `"Now compare this year with the previous one"`
7. `"Which sectors fit my focus area for that period?"`

""")
    

# Main Chat Interface

col_chat, col_debug = st.columns([3,1])
with col_chat:
    st.subheader("Chat")

    for role, text, _ in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(text)

    user_input = st.chat_input("Ask something about finance, markets, or reference earlier context...")

    if user_input:
        with st.chat_message("user"):
            st.markdown(user_input)
        with st.spinner("Thinking..."):
            reply, debug= chat(user_input, st.session_state.conv_state)

        with st.chat_message("assistant"):
            st.markdown(reply)
        
        st.session_state.chat_history.append(("user", user_input, {}))
        st.session_state.chat_history.append(("assistant", reply, debug))

        st.rerun()


# Debug Panel

with col_debug:
    st.subheader("Last Turn Debug")

    last_debug= None
    for role, _, dbg in reversed(st.session_state.chat_history):
        if role == "assistant" and dbg:
            last_debug=dbg
            break
    if last_debug:
        st.markdown(f"**Turn:** {last_debug['turn']}")
        st.markdown("**Newly Stored Memories:**")
        if last_debug["newly_stored"]:
            for m in last_debug["newly_stored"]:
                st.success(f"`{m['key']}`=`{m['value']}`")
        else:
            st.caption("_(none this turn)_")
            
        st.markdown("**Memories Recalled/Injected:**")
        if last_debug["memories_recalled"]:
            for m in last_debug["memories_recalled"]:
                st.info(f"`{m['key']}`= `{m['value']}`")
        else:
            st.caption("_(none needed)_")
        st.markdown("**All Stored Memories:**")
        if last_debug["all_memories"]:
            st.json(last_debug["all_memories"])
        else:
            st.caption("_(memory bank empty)_")
            
        st.markdown(f"**Sliding Window:** {last_debug['recent_window_turns']} recent turns")
    else:
        st.info("Debug info appears here after the first message.")
                


