from langchain_aws import ChatBedrockConverse

# from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompts import ChatPromptTemplate

from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv


load_dotenv()


prompt1 = ChatPromptTemplate.from_template(
    "Generate a detailed report on the following topic: {input}"
)

prompt2 = ChatPromptTemplate.from_template(
    "generate 2 point summary for the following text: {text}"
)


model = ChatBedrockConverse(
    model_id="openai.gpt-oss-120b-1:0"
)

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

result = chain.invoke({"input": "Explain api in simple words"})

print(result)