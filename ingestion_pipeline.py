from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_ollama import OllamaEmbeddings
import os
from pprint import pprint
load_dotenv()

def load_docs(docs_path="docs"):
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"Folder not found in {docs_path}")
    loader=DirectoryLoader(
        path=docs_path,
        glob="*.pdf",
        loader_cls=PyPDFLoader
    )

    documents=loader.load()
    if(len(documents)==0):
        raise FileNotFoundError(f"No documents were loaded from the path {docs_path}")
    # for i,doc in enumerate(documents):
    #     print(f" File name : {doc.metadata['source']}")
    #     print(f" Content Lenght : {len(doc.page_content)}")
    #     print(f"Content : {doc.page_content}")
    return documents


def chunking_doc(documents,chunk_size=1000,chunk_overlap=0):
    text_splitter=CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks=text_splitter.split_documents(documents)
    for i,doc in enumerate(documents[:3]):
        print(f" File name : {doc.metadata['source']}")
        print(f" Content Lenght : {len(doc.page_content)}")
    
    return chunks

def vectorize(chunks,persist_directory="db/chroma_db"):
    model=OllamaEmbeddings(
        model="nomic-embed-text",
        dimensions=1024
    )
    vectorstore=Chroma.from_documents(
        documents=chunks,
        embedding=model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space":"cosine"}
    )
    print("Stored to db")
    return vectorstore

def main():
    # Loading data
    documents=load_docs('docs')
    
    # Chunking 
    chunks=chunking_doc(documents)
    # embedding
    vectorstore=vectorize(chunks)

if __name__ == "__main__":
    main()