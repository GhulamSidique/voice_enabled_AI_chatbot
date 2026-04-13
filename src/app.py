import streamlit as st
from chat_llm import LLM

# ... (keep your existing imports and LLM class definition above) ...

def run_streamlit_app():
    st.title("🤝 Voice-Enabled AI Agent")
    
    # 1. Initialize the LLM Class in Session State so it doesn't reload every click
    if "llm_bot" not in st.session_state:
        with st.status("Initializing AI Engine...", expanded=True) as status:
            bot = LLM()
            bot.llm_setup()
            bot.prompt_setup()
            bot.qa_chain()
            st.session_state.llm_bot = bot
            status.update(label="AI Ready!", state="complete", expanded=False)

    # 2. Initialize Chat History
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # 3. Display existing chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # 4. Handle User Input
    if prompt := st.chat_input("Ask about the school..."):
        # Add user message to UI
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # 5. Generate Response
        with st.chat_message("assistant"):
            if st.session_state.llm_bot.chain is None:
                st.error("QA Chain not initialized. Check logs.")
            else:
                try:
                    with st.spinner("Thinking..."):
                        # Corrected keys for RetrievalQA
                        result = st.session_state.llm_bot.chain.invoke({"query": prompt})
                        response = result["result"]
                        
                        st.markdown(response)
                        
                        # Save assistant response to history
                        st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    st.error(f"Error: {e}")
                    st.exception(e)

if __name__ == "__main__":
    run_streamlit_app()