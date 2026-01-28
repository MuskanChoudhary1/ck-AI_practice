from langchain_aws import ChatBedrockConverse
from dotenv import load_dotenv

import streamlit as st


load_dotenv()

model = ChatBedrockConverse(
    model_id="openai.gpt-oss-120b-1:0"
)

st.header("Reasearch Assistant")

user_input = st.text_input("enter your prompt here")

if st.button("Summarize"):
    result = model.invoke(user_input)
    st.write(result.content)