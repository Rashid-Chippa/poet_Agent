import os
from dotenv import load_dotenv
from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel, RunConfig, trace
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

# Poet agent  --> 1. Generate a poem about a given topic
poet_agent= Agent(
    name="Poet Agent",
    instructions="""Your a Poet Agent and your role is to generate a two-stanza poem or process an input poem.
        poem can be lyrics (emotional), narrative (storytelling), or dramatic (performance).
        if your are asked without a poem, generate a short two-stanza poem on emotions. """,
)

# Analyst agent for different poetry types --> 2. Analyze the poem and determine its type
lyrics_analyst_agent= Agent(
    name="Lyrics Analyst Agent",
    instructions="""Your  Analyze Lyrics poetry on emotions, feelings, and musicality .
            provide insights about the poem's mood, use of rhythm, and personal voice """,
)
narrative_analyst_agent= Agent(
    name="Narrative Analyst Agent",
    instructions="""Your  Analyze Narrative poetry focusing on storytelling elements: plot, characters, and imagery .
            provide insights about the poem's mood. """,
)
dramatic_analyst_agent= Agent(
    name="Dramatic Analyst Agent",
    instructions="""Your  Analyze Dramatic poetry emphasizing voices, dialogue, and performance aspects .
            provide insights about the poem's mood. """,
)

# Custom Parent agent with post processing logic

class CustomParentAgent(Agent):
    async def run(self, input, config):
        #Step 1:Send the poet agent
        poet_output = await poet_agent.run(input, config)
        
        # step 2: Detect poem type(basic keywords check)
        poem_text = poet_output.lower()
        
        if "dialogue" in poem_text or "voice" in poem_text or "stage" in poem_text:
            next_agent = dramatic_analyst_agent
        elif "story" in poem_text or "character" in poem_text or "event" in poem_text:
            next_agent = narrative_analyst_agent
        else:
            next_agent = lyrics_analyst_agent
            # step 3: send to the correct Analyst Agent
        final_output = await next_agent.run(poet_output.output, config)
        return final_output
    
    # use custom parent agent place or triagent
    
parent_agent = CustomParentAgent(
    name="Parent Poet Orchestrator",
    instructions="""You are a poet orchestrator agent for poetry tasks,
    When given a request or a poem, first delegate to the poet agent to generate or process poem.
    after receiving the poem detect whether it is a lyrics, narrative, or dramatic poetry.
    then, send the poem to the appropriate analyst agent for analysis.
    delegate the poem to the corresponding analyst agent for deeper analyst.
    if the type is unclear or multiple types apply delegate to all analysts.
    if the query is unrelated to the poetry respond politely and do not delegate.
    Finally, return the analysis results to the user.
    """,
    handoffs=[poet_agent, lyrics_analyst_agent, narrative_analyst_agent, dramatic_analyst_agent]
)
# Runner

async def main():
    with trace("Handoffs Homework Full Example"):
        poem_or_query = """
        bhindi tinday allo kai achar,
        khalo mulli paratha.
        aur maro dakar.
        thani pay kisi sajar ki tanha bulbul,
        tha koi udas betha.
        khata tha kai raat sir pa aai,
        uranay chugnay mai din guzara."""
        # The sun sets in crimson fire,
        # My heart aches with lost desire.

        # In silent shadows, I remain,
        # Whispering dreams in falling rain.
        # """
        result = await Runner.run(
            parent_agent,
            poem_or_query,
            run_config=config
        )
        print("--- Final Output ---")
        rich.print(result.final_output)
        print("--- Last Agent ---")
        print(result.last_agent.name)
        # rich.print(result.new_items)
if __name__ == "__main__":
    asyncio.run(main())