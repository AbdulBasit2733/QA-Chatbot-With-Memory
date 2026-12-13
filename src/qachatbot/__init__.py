# def main() -> None:
#     print("Hello from qachatbot!")

import streamlit as st
from langchain.chat_models import init_chat_model
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
import os

## PAGE CONFIG

st.set_page_config(page_title="LangChain Chatbot", page_icon=":robot_face:00")

st.title("LangChain Chatbot :robot_face:")
st.markdown("Learn how to build a chatbot using LangChain and Streamlit.")

with st.sidebar:

    st.header("Settings")
    api_key = st.text_input(
        "Enter your Groq API Key",
        type="password",
        help="You can get your API key from https://platform.groq.com",
    )
    model_name = st.selectbox(
        "Select a model",
        ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
        help="Select the model you want to use for the chatbot.",
    )

    if st.button("Clear Chat"):
        st.session_state["messages"] = []
        st.rerun()


if "messages" not in st.session_state:
    st.session_state["messages"] = []


# INITIALIZE CHAT MODEL


def get_chain(api_key, model_name):
    if not api_key:
        st.warning("Please enter your Groq API Key in the sidebar.")
        return None

    llm = ChatGroq(
        groq_api_key=api_key, model_name=model_name, temperature=0.7, streaming=True, 
    )
    prompt = ChatPromptTemplate.from_messages(
        [("system", "You are a helpful assistant."), ("human", "{question}")]
    )

    chain = prompt | llm | StrOutputParser()
    return chain


chain = get_chain(api_key, model_name)

if not chain:
    st.warning("Please enter your Groq API Key in the sidebar.")
    st.markdown(
        "You can get your API key from [Groq Platform](https://platform.groq.com)."
    )

else:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    if question := st.chat_input("Ask me anything!"):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""

            try:
                for chunk in chain.stream({"question": question}):
                    full_response += chunk
                    message_placeholder.markdown(full_response + " ")

                message_placeholder.markdown(full_response)

                st.session_state.messages.append(
                    {"role": "assistant", "content": full_response}
                )
            except Exception as e:
                st.error(f"Error:{str(e)}")


## Examples
st.markdown("### Example Questions")
st.markdown("- Try these questions?")
col1, col2 = st.columns(2)
with col1:
    st.markdown("- What is LangChain?")
    st.markdown("- How do I use LangChain with Streamlit?")
    st.markdown("- Can you explain the concept of prompt engineering?")
with col2:
    st.markdown("- What are some best practices for building chatbots?")
    st.markdown("- How can I integrate LangChain with other APIs?")
    st.markdown(
        "- Can you provide an example of a multi-turn conversation using LangChain?"
    )
st.markdown("### Note")
st.markdown(
    "This is a simple chatbot built using LangChain and Streamlit. You can ask it questions and it will respond based on the model you selected. Make sure to enter your Groq API Key in the sidebar to use the chatbot."
)
