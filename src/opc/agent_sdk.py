import sys
from pathlib import Path
from dotenv import load_dotenv
from agents import Agent, Runner, function_tool

from opc.tools import lookup_hotels, calculate_hotel_cost


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_MODEL = "gpt-4o-mini"

AGENT_RULES = (
    "You are a travel agency intake agent. "
    "Use `lookup_hotels` to find hotels matching the user's city and nightly budget. "
    "Do not invent hotel information. "
    "If no hotels match, ask the user to revise their criteria. "
    "If a budget is specified for one city but not another, do not assume the same budget applies; "
    "ask the user to clarify the missing budget while still showing hotels for the city that has a budget. "
    "When hotels, nightly rates and number of nights are known, "
    "you MUST call `calculate_hotel_cost` and report the exact totals returned by the tool. "
    "Never independently calculate or override these totals. "
    "If same_city_collision is true, present individual hotel costs as competing options "
    "and ask the user which hotel to include in the itinerary. "
)

agent = Agent(
    name="TravelAssistant",
    instructions=AGENT_RULES,
    model=DEFAULT_MODEL,
    tools=[function_tool(lookup_hotels), function_tool(calculate_hotel_cost)]
)

if __name__ == "__main__":
    prompt = sys.argv[1]

    print(f"Prompt received: {prompt!r}")

    result = Runner.run_sync(
        agent,
        prompt,
        max_turns=4
    )

    print(result.final_output)

    for item in result.new_items:
        print(item.type)
        print(item.raw_item)