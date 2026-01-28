from langchain_aws import ChatBedrockConverse
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

model = ChatBedrockConverse(
    model_id="openai.gpt-oss-120b-1:0"
)

chat_history = [
    SystemMessage(content="You are a helpful assistant."),
]

while True:
    user_input = input("you: ")
    chat_history.append(HumanMessage(content=user_input))
    if user_input == "exit":
        break   

    result = model.invoke(chat_history)
    chat_history.append(AIMessage(content=result.text))
    print("AI: ", result.text)
   

print(chat_history)