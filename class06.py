import os
from dotenv import load_dotenv
from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel, RunConfig, trace, function_tool
import asyncio
from agents.extensions.handoff_prompt import RECOMMENDED_PROMPT_PREFIX
import rich

# Load the environment variables from the .env file
load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")

# Check if the API key is present; if not, raise an error
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is not set. Please ensure it is defined in your .env file.")

#Reference: https://ai.google.dev/gemini-api/docs/openai
external_client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client
)

config = RunConfig(
    model=model,
    model_provider=external_client,
    
)

@function_tool
def current_weather():
    return "sunny"

@function_tool
def current_location():
    return "govener house karachi sindh."

plant_agent = Agent(
    name="Plant Agent",
    instructions=" You are a plant agent. you task is to answer user query related to plant."
)

medicine_agent = Agent(
    name="Medicine Agent",
    instructions="You are a medicine agent. Your task is to answer user query related to medicine.",
    model="gpt3"
)

parent_agent = Agent(
    name="Parent Agent",
    instructions="""You are a parent agent. Your task is to delegate the user query to the appropriate agent. And call the tool by your self.
    Delegate plant and flower related queries to the plant agent.
    Delegate medicine related queries to the medicine agent.
    any quey other than plan and medicine keep it to yourself and deny the user query.
    You also have tools available like current_weather and current_location.  
    """,
    handoffs=[plant_agent, medicine_agent],
    tools=[current_location, current_weather]
)

async def main():
    with trace("class06"):
        result= await Runner.run (
            parent_agent, """
            what are red blood cells?
            what is my current location?
            what is photosynthesis?
            what is weather today? 
            what are pollen grain and ovule in flowers ?
            """,
            run_config=config)
        rich.print(result.final_output)
        print("Last Agent ==>", result.last_agent.name)
        
if __name__ == "__main__":
    asyncio.run(main())        
        