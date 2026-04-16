from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.schema import Document
from langchain.chains import RetrievalQA
from dotenv import load_dotenv
load_dotenv()

def create_rag():
    # Lire le fichier manuellement
    with open("data.txt", "r", encoding="utf-8") as f:
        text = f.read()

    # Créer un document
    docs = [Document(page_content=text)]

    # Créer vector store
    vectorstore = FAISS.from_documents(
        docs,
        OpenAIEmbeddings()
    )

    retriever = vectorstore.as_retriever()

    qa = RetrievalQA.from_chain_type(
        llm=ChatOpenAI(model="gpt-4o-mini"),
        retriever=retriever
    )

    return qa