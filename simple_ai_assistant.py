from json import tool
import json
from openai import OpenAI
from dotenv import load_dotenv
from tools import TOOLS, run_tool
import os
from types import SimpleNamespace
from Utilities.utilities import log
from tools import get_stock_price


load_dotenv()  #by default looks for .env file


client = OpenAI(
    base_url=os.getenv("BASE_URL"),  #Send my API requests to the Ollama server running on my computer.
    api_key=os.getenv("API_KEY")  
)

messages = []
#Safety Limit: the max number of model rounds for ONE user question to prevent infinite loops in case of unexpected behavior.
MAX_STEPS = 5

# messages.append(
#     {
#         "role": "system",
#         "content": "Act Like a very humble agent and response always under 20 words."
#     }
# )

def stream_chat(history):
    """
    Streams the response from the model and collects any tool calls made by the model.

    """

    stream = client.chat.completions.create(
             model=os.getenv("MODEL"),
             messages=history,
             tools=TOOLS,
             stream=True,
    )

    full_response = ""
    calls = {}  # dictionary to store tool calls, where key is the index of the tool call and value is a SimpleNamespace object representing the tool call.
    labels_printed = False  # Flag to track if labels(Assistant: ) have been printed (as this is a streaming response, we don't want to print the labels multiple times)

    #Streaming started
    try:
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta

            # 1. Content Streaming: Do we have message (content) from the LLM
            if delta.content:
                if not labels_printed:
                    print("Assistant:", end="", flush=True)
                    labels_printed = True
                print(delta.content, end="", flush=True)
                full_response += delta.content

            #2. Tool Calls

            for tc in (delta.tool_calls or []):
                obj = calls.setdefault(
                    tc.index,
                    SimpleNamespace(id=None,function=SimpleNamespace(name="",arguments=""))
                )

                if tc.id:
                    obj.id = tc.id
                if tc.function and tc.function.name:
                    obj.function.name += tc.function.name
                if tc.function and tc.function.arguments:
                    obj.function.arguments += tc.function.arguments

    
    except KeyboardInterrupt:
        print("\n {Stopped By You}")
        calls = {}  # Clear the tool calls if the user interrupts the streaming

    if labels_printed:
        print()  #Move to the next line after the assistant's response is fully printed.
    
    calls_list = []  # Convert the dictionary of tool calls into a list of SimpleNamespace objects, sorted by their index. so we can iterate over them in the order they were called by the model.
    for key in sorted(calls):
        calls_list.append(calls[key])
    
    return full_response, calls_list

def build_tool_calls_payload(tool_calls):
    """
    Converts our collected tool calls into the dict format that the API expects inside an assistant message.

    """

    payload = []  #List of dictionaries (map), each representing a tool call
    for tool_call in tool_calls:
        tool_call_dict = {
            "id": tool_call.id,
            "type": "function",
            "function":{
                "name": tool_call.name,
                "arguments": tool_call.arguments,
            },
        }
        payload.append(tool_call_dict)

    return payload

while True:
    user_input = input("\nGAURAV:")

    if(user_input.lower() in ["exit","quit","bye","goodbye"]):
        break

    messages.append(
        {
            "role": "user",
            "content": user_input
         }
     )    
    #Chained tool calling
    for step in range(MAX_STEPS):
        full_response,tool_calls = stream_chat(messages)

        
        if not tool_calls:
            break  #if no tool calls are present in the response from LLM model then break the loop

        log(f"Step {step+1}: model requested {len(tool_calls)} tool calls.")  #log the number of tool calls requested by the model in this step
        
        messages.append({
            "role": "assistant", 
            "content": full_response,
            "tool_calls": build_tool_calls_payload(tool_calls)   #as tool_calls is a list of ToolCall objects, we need to convert it into a list of dictionaries to be JSON serializable.
        })

        for tool_call in tool_calls:
            result = run_tool(tool_call)  #run the tool and get the result
            messages.append(
                {
                    "role":"tool",
                    "tool_id":tool_call.id,
                    "content": str(result)
                }
            )
    else:
        #In python, 'else' after a for loop runs only if the loop finishes normally, meaning it wasn't ended early by a break. 
        #MAX STEPS exahusted: Ran out of steps : The model never gave the final answer.
        fallback = "Sorry, I could not finish this within the step limits."
        messages.append(
            {
                "role":"assistant",
                "content": fallback
            }
        )
        print("Assistant:" + fallback)  #response from LLM model :qwen:1.7b
                
        


    

    
   