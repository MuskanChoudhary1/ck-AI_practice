from dotenv import load_dotenv
# from langchain_openai import ChatOpenAI
# from langchain_bedrock import Bedrock
from langchain_aws import ChatBedrockConverse


from langchain_core.prompts import ChatPromptTemplate
# from langchain.chains import LLMChain

# from langchain.llms import Bedrock
import streamlit as st
import langchain_helper
import langchain

print(langchain.__version__)  # prints the version of the langchain module.

# print(langchain_helper.__file__)  tells the exact file path from where that module was loaded.

st.title("Restaurant Name Generator")

cuisine = st.sidebar.selectbox("Pick a cuisine", ("Italian", "Chinese", "Mexican", "Indian"))


if cuisine:
    response = langchain_helper.generate_restaurant_name_and_items(cuisine)

    # st.header("Restaurant Name")
    st.header(response['restaurant_name'])

    manu_items = response['menu_items'].split(', ')
    # st.subheader("Menu Items")
    for item in manu_items:
        # st.write(f"- {item}")
        st.write("-", item)



# Load from .env
load_dotenv()

# Model (LLM brain)
# llm = ChatOpenAI(
#     model="gpt-3.5-turbo",
#     temperature=0
# )


llm = ChatBedrockConverse(
    model_id="openai.gpt-oss-120b-1:0",
    # model_provider="bedrock", 
    region_name="ap-south-1"
)


# prompt = PromptTemplate(
#     input_variables=["topic"],
#     template="Explain {topic} in simple words."
# )

# Prompt (LCEL compatible)
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("human", "{input}")
])


# chain = LLMChain(llm=llm, prompt=prompt)
chain = prompt | llm


# Send a simple string
# response = llm.invoke("hi")
# response = chain.invoke({"input": "check today weather in delhi"})
response = chain.invoke({"input": "What is the capital of India?"})



# Print output
print(response.content)
# print(response)

# response = chain.run("LangChain")

# print(type(response))
