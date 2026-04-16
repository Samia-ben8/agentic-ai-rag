from dotenv import load_dotenv
from agent import create_agent, guardrail, safe_run
from rag import create_rag

rag = create_rag()

print(rag.run("Qu'est-ce que le RAG ?"))
load_dotenv()

agent = create_agent()

while True:
    query = input(">> ")

    query = guardrail(query)

    if query == "Requête interdite.":
        print(query)
        continue

    response = safe_run(agent, query)

    print(response)