import os
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun


load_dotenv()

@tool
def calculate_bmi(weight_kg: float, height_cm: float) -> str:
    """Calculate BMI given weight in kilograms and height in centimetres."""
    height_m = height_cm / 100
    bmi = weight_kg / (height_m ** 2)
    if bmi < 18.5:
        category = "Underweight"
    elif bmi < 25:
        category = "Normal weight"
    elif bmi < 30:
        category = "Overweight"
    else:
        category = "Obese"
    return f"BMI: {bmi:.1f} — Category: {category}"

@tool
def calculate_calories_burned(weight_kg: float, duration_minutes: float, activity: str) -> str:
    """Calculate calories burned given weight in kg, duration in minutes, and activity type: running, cycling, walking, or swimming."""
    met_values = {
        "running": 9.8,
        "cycling": 7.5,
        "walking": 3.5,
        "swimming": 8.0,
    }
    met = met_values.get(activity.lower(), 5.0)
    calories = (met * weight_kg * duration_minutes) / 60
    return f"Calories burned doing {activity} for {duration_minutes:.0f} minutes: {calories:.0f} kcal"

@tool
def calculate_one_rep_max(weight_lifted: float, reps: int) -> str:
    """Calculate estimated one rep max using the Epley formula given weight lifted in kg and number of reps performed."""
    if reps == 1:
        return f"One Rep Max: {weight_lifted:.1f} kg"
    one_rm = weight_lifted * (1 + reps / 30)
    return f"Estimated 1RM: {one_rm:.1f} kg (lifted {weight_lifted}kg for {reps} reps)"

search_tool = DuckDuckGoSearchRun()

llm = ChatOpenAI(
    model="openrouter/free",
    openai_api_base="https://openrouter.ai/api/v1",
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    temperature=0.7,
    max_tokens=700
)

calculator_tools = [calculate_bmi, calculate_calories_burned, calculate_one_rep_max]
llm_with_calc_tools = llm.bind_tools(calculator_tools)

search_tools = [search_tool]
llm_with_search_tool = llm.bind_tools(search_tools)

class FitCoachState(TypedDict):
    messages: Annotated[list, add_messages]
    next: str

MEMBERS = ["workout_agent", "search_agent", "calculator_agent"]
ROUTE_OPTIONS = MEMBERS + ["FINISH"]


SUPERVISOR_PROMPT = f"""You are the supervisor of FitCoach AI, managing these specialist agents:

- workout_agent: creates workout plans, gives exercise form/technique advice,
  general fitness and nutrition guidance from existing knowledge.
- search_agent: searches the web for current information — latest fitness research,
  exercise tutorials, news, or anything requiring up-to-date information.
- calculator_agent: performs numeric fitness calculations — BMI, calories burned,
  one rep max. Use this whenever the user gives numbers and wants a calculation.

Given the conversation, decide which agent should act next.
If the user's request has been fully answered, respond with FINISH.

Respond with EXACTLY ONE WORD from this list: {ROUTE_OPTIONS}
Do not explain. Do not add punctuation. Just the single word."""

def supervisor_node(state: FitCoachState) -> dict:
    messages = [SystemMessage(content=SUPERVISOR_PROMPT)] + state["messages"]
    response = llm.invoke(messages)
    decision = response.content.strip()

    print(f"[Supervisor decided: {decision}]")

    if decision not in ROUTE_OPTIONS:
        decision = "FINISH"

    last_message = state["messages"][-1]
    no_agent_has_answered_yet = isinstance(last_message, HumanMessage)

    if no_agent_has_answered_yet and decision == "FINISH":
        decision = "workout_agent"  

    return {"next": decision}

def route_supervisor(state: FitCoachState) -> str:
    if state["next"] == "FINISH":
        return END
    return state["next"]

WORKOUT_PROMPT = """You are the Workout Agent inside FitCoach AI.
You create workout plans, explain exercise form and technique,
and give general nutrition/fitness guidance from your own knowledge.
Be practical, structured, and safe. Do not perform numeric calculations
or claim to search the web — those are other agents' jobs."""

def workout_agent(state: FitCoachState) -> dict:
    messages = [SystemMessage(content=WORKOUT_PROMPT)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [AIMessage(content=response.content, name="workout_agent")]}


SEARCH_PROMPT = """You are the Search Agent inside FitCoach AI.
You use the web search tool to find current information — fitness research,
exercise tutorials, news, or anything requiring up-to-date facts.
Always use the search tool for factual or current queries.
Summarise findings clearly for the user."""

def search_agent(state: FitCoachState) -> dict:
    messages = [SystemMessage(content=SEARCH_PROMPT)] + state["messages"]
    response = llm_with_search_tool.invoke(messages)
    return {"messages": [response]}

search_tool_node = ToolNode(search_tools)

def route_search(state: FitCoachState) -> str:
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "search_tools"
    return "supervisor"

CALCULATOR_PROMPT = """You are the Calculator Agent inside FitCoach AI.
You perform fitness calculations using your tools: BMI, calories burned,
and one rep max. Always use a tool to get exact numbers — never estimate
manually. After getting tool results, explain them clearly to the user."""

def calculator_agent(state: FitCoachState) -> dict:
    messages = [SystemMessage(content=CALCULATOR_PROMPT)] + state["messages"]
    response = llm_with_calc_tools.invoke(messages)
    return {"messages": [response]}

calculator_tool_node = ToolNode(calculator_tools)

def route_calculator(state: FitCoachState) -> str:
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "calculator_tools"
    return "supervisor"

graph = StateGraph(FitCoachState)

graph.add_node("supervisor", supervisor_node)
graph.add_node("workout_agent", workout_agent)
graph.add_node("search_agent", search_agent)
graph.add_node("search_tools", search_tool_node)
graph.add_node("calculator_agent", calculator_agent)
graph.add_node("calculator_tools", calculator_tool_node)

graph.add_edge(START, "supervisor")

graph.add_conditional_edges(
    "supervisor",
    route_supervisor,
    {
        "workout_agent": "workout_agent",
        "search_agent": "search_agent",
        "calculator_agent": "calculator_agent",
        END: END,
    },
)

graph.add_edge("workout_agent", "supervisor")

graph.add_conditional_edges(
    "search_agent",
    route_search,
    {"search_tools": "search_tools", "supervisor": "supervisor"},
)
graph.add_edge("search_tools", "search_agent")

graph.add_conditional_edges(
    "calculator_agent",
    route_calculator,
    {"calculator_tools": "calculator_tools", "supervisor": "supervisor"},
)
graph.add_edge("calculator_tools", "calculator_agent")

memory = MemorySaver()
app = graph.compile(checkpointer=memory)

config = {"configurable": {"thread_id": "fitcoach-session-1"},
          "recursion_limit": 25
}

print("FitCoach AI (multi-agent) is ready. Type 'quit' to exit.\n")

while True:
    user_input = input("You: ").strip()
    if user_input.lower() == "quit":
        print("FitCoach: Stay consistent. Goodbye!")
        break
    if not user_input:
        continue

    result = app.invoke(
        {"messages": [HumanMessage(content=user_input)], "next": ""},
        config
    )
    print(f"\nFitCoach: {result['messages'][-1].content}\n")