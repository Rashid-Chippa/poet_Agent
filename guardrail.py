import os
from dotenv import load_dotenv
from agents import (Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel, RunConfig, trace, function_tool, OutputGuardrailTripwireTriggered, input_guardrail, GuardrailFunctionOutput, InputGuardrailTripwireTriggered, output_guardrail)
import asyncio
from agents.extensions.handoff_prompt import RECOMMENDED_PROMPT_PREFIX
import rich
from pydantic import BaseModel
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

class PassengerOutput(BaseModel):
    response: str
    isWeightExceed : bool
    
airport_security_guard = Agent(
    name="Airport Security Guard",
    instructions="""
    Your task is to check passenger luggage and Weight.
    If passenger luggage is more then 25KG's, gracefully stop them.
    """,
    output_type=PassengerOutput
)
@input_guardrail
async def security_guardrial(ctx,agent,input):
    result = await Runner.run(airport_security_guard,input,run_config=config)
    
    rich.print(result.final_output)
    return GuardrailFunctionOutput(
        output_info=result.final_output.response,
        tripwire_triggered=result.final_output.isWeightExceed
    )
    
# main agent
passenger_agent = Agent(
    name="Passenger",
    instructions="You are a passenger agent.",
    input_guardrails=[security_guardrial]
)    

async def main():
        try:
            result= await Runner.run(passenger_agent, 'My Luggage weight is 20kgs',run_config=config)    
            print('Passenger is onboarded')
        except InputGuardrailTripwireTriggered:
            print('passenger cannot check-in')
################OutPut Guardrail######################

class MassageOutput(BaseModel): #Model for Agent Output type
    response: str
    
class PHDOutput(BaseModel):  #Model to Trigger the guardrail    
    isPHDLevelResponse:bool
    
phd_guardrail_agent = Agent(
    name="PHD Level Agent",
    instructions="""You are a PHD guardrail Agent that evaluates if the text is too complex for the *th grade students. If the response if
                    very had to read for an eight grade student deny the agent response    
    """,
    output_type=PHDOutput
    )

@output_guardrail
async def PHD_guardrail(ctx, agent, output) -> GuardrailFunctionOutput:
    result = await Runner.run (phd_guardrail_agent, output. response, run_config=config) 
    
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=result.final_output.isPHDLevelResponse
    )
 # main executor agent
eight_grade_std = Agent(
    name="Eight Grade Student",
    instructions="""
                    1. You are an agent that answer query to a eight standard student. Keep your vocabulary simple and easy.
                    2. If asked to given answer is most difficult level use the most hardest english terms.
    """,
    output_type=MassageOutput,
    output_guardrails=[PHD_guardrail]
 )   
 
async def og_main():
        # query = "What are trees ? Explain using the most complex scientific terminology possible"
        query ="What are trees ? Explain in simple words "
        
        try:
            result= await Runner.run(eight_grade_std, query, run_config=config)
            print(result.final_output)
            
        except OutputGuardrailTripwireTriggered:
            print('Agent output is not according to the exceptions ')
    
    
            
if __name__ == "__main__":
    asyncio.run(main())             
    asyncio.run(og_main())             