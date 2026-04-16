from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent
from langchain.tools import tool
from memory import get_memory
from langchain_community.tools import DuckDuckGoSearchRun

@tool
def calculator(expression: str) -> str:
    """Calcule une expression mathématique. Utilise les résultats précédents si nécessaire."""
    return str(eval(expression))


def create_agent():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    search = DuckDuckGoSearchRun()

    tools = [calculator, search]

    memory = get_memory()

    agent = initialize_agent(
        tools=tools,
        llm=llm,
        memory=memory,
        verbose=True,
        handle_parsing_errors=True
    )

    return agent


def guardrail(user_input):
    if "hack" in user_input.lower():
        return "Requête interdite."
    return user_input


def safe_run(agent, query):
    try:
        return agent.run(query)
    except Exception as e:
        return f"Erreur détectée: {str(e)}"