from langchain_aws import ChatBedrockConverse
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage


from langchain.tools import tool
import os 
import json

import requests
from langchain_core.tools import InjectedToolArg
from typing import Annotated
from langchain_core.messages import ToolMessage



load_dotenv()

# tool create 
@tool
def get_conversion_factor(base_currency: str, target_currency: str) -> float:
    """
    This function fetches the currency conversion factor between a given base currency and a target currency 
    """
    url = f'https://v6.exchangerate-api.com/v6/bc4ef1aa05cdf2c2b1f09048/pair/{base_currency}/{target_currency}'

    response = requests.get(url)
    return response.json()
    # print(response.json())

get_conversion_factor.invoke({'base_currency':'USD', 'target_currency':'INR'})


@tool
# def convert(base_currency_value:int, conversion_rate:float) -> float:
def convert(base_currency_value:int, conversion_rate:Annotated[float, InjectedToolArg]) ->float:
    """
    given a currency conversion rate this function calculates the target currency value from a given base currency value 
    """
    return base_currency_value*conversion_rate
    

convert.invoke({'base_currency_value':10, 'conversion_rate':85.16})


# tool binding

llm = ChatBedrockConverse(  
    model_id = "arn:aws:bedrock:ap-south-1:059356703210:application-inference-profile/23ug5hdxvz8i",
    provider = "anthropic",
    region_name=os.getenv("AWS_REGION")
)

llm_with_tools = llm.bind_tools([get_conversion_factor, convert])

#tool calling

messages = [HumanMessage('what is the conversion factor between USD and INR, and based on that can you convert 10 USD to INR')]
# print(message)

# ai_message = llm_with_tools.invoke(messages)

# print(ai_message)
# print(ai_message.tool_calls)


conversion_rate=None
while True:
    ai_message = llm_with_tools.invoke(messages)
    messages.append(ai_message)

    # If the model is done, print answer and stop
    if not ai_message.tool_calls:
        print("\nFINAL ANSWER:")
        print(ai_message.content)
        break

    # Execute requested tools
    for tool_call in ai_message.tool_calls:

        if tool_call["name"] == "get_conversion_factor":
            result = get_conversion_factor.invoke(tool_call["args"])

            conversion_rate = result["conversion_rate"]

            tool_message = ToolMessage(
                content=json.dumps(result),
                tool_call_id=tool_call["id"],
            )
            messages.append(tool_message)

        elif tool_call["name"] == "convert":
            tool_call["args"]["conversion_rate"] = conversion_rate
            result = convert.invoke(tool_call["args"])

            tool_message = ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"],
            )
            messages.append(tool_message)

