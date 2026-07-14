from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.messages import AIMessage,HumanMessage
from pprint import pprint
load_dotenv()

presistent_directory="db/chroma_db"

embedding_model=OllamaEmbeddings(
    model="nomic-embed-text",
    dimensions=1024
)

db=Chroma(
    persist_directory=presistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space":"cosine"}
)
retreiver=db.as_retriever(
    search_kwargs={"k":3}
)

@tool
def retrieve_documents(query: str) -> str:
    """Retrieve relevant documents from the knowledge base."""
    docs = retreiver.invoke(query)
    return "\n\n".join(doc.page_content for doc in docs)

model=ChatGroq(
    model="openai/gpt-oss-20b"
)
system_prompt = "You are a SEBI regulations assistant . Answer only from the retrieved documents. If unsure, say so.If the query is not related to the SEBI rules or finanical policies specify that you are SEBI regulations assistant "
agent=create_agent(
    model=model,

    tools=[retrieve_documents],
    system_prompt=system_prompt
)

while True:
    query=input("Please enter the query to be searched or enter -1 to exit\n")
    if query=="-1":
        print(".......Exiting.......")
        break
    response=agent.invoke({'messages': [HumanMessage(content=query)]})
    pprint(response['messages'][-1].content)