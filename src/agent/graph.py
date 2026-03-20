import nest_asyncio
import operator
from google import genai
from typing import List
from typing_extensions import TypedDict, Annotated
import os
import tempfile
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import SKLearnVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AnyMessage, get_buffer_string

RAG_PROMPT = """You are an assistant for question-answering tasks. 
Use the following pieces of retrieved context to answer the latest question in the conversation. 
If you don't know the answer, just say that you don't know. 
The pre-existing conversation may provide important context to the question.
Use three sentences maximum and keep the answer concise.

Conversation: {conversation}
Context: {context} 
Question: {question}
Answer:"""

def get_vector_db_retriever():
    persist_path = os.path.join(tempfile.gettempdir(), "union.parquet")
    # Use free HuggingFace embeddings instead of OpenAI
    embd = HuggingFaceEmbeddings(model_name="/tmp/all-MiniLM-L6-v2")

    # If vector store exists, then load it
    if os.path.exists(persist_path):
        print(f"db:{persist_path} found. loading full set")
        vectorstore = SKLearnVectorStore(
            embedding=embd,
            persist_path=persist_path,
            serializer="parquet"
        )
        return vectorstore.as_retriever(lambda_mult=0)

    # Otherwise, index LangSmith documents and create new vector store
    print(f"db:{persist_path} not found. creating small set")
    urls = [
        "https://docs.smith.langchain.com/",
        "https://docs.smith.langchain.com/how_to_guides/tracing",
        "https://docs.smith.langchain.com/how_to_guides/evaluation",
        "https://docs.smith.langchain.com/how_to_guides/datasets",
    ]
    loader = WebBaseLoader(urls)
    ls_docs = loader.load()
    print(f"Loaded {len(ls_docs)} documents")
    if len(ls_docs) == 0:
        raise ValueError("No documents were loaded from urls. Check URL and network connection.")

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=500, chunk_overlap=0
    )
    doc_splits = text_splitter.split_documents(ls_docs)
    print(f"Created {len(doc_splits)} document splits")
    if len(doc_splits) == 0:
        raise ValueError("No document splits created")

    vectorstore = SKLearnVectorStore.from_documents(
        documents=doc_splits,
        embedding=embd,
        persist_path=persist_path,
        serializer="parquet"
    )
    vectorstore.persist()
    return vectorstore.as_retriever(lambda_mult=0)


nest_asyncio.apply()

retriever = get_vector_db_retriever()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite", # Similar  to 4o-mini
    temperature=0,
)


# Define Graph state
class GraphState(TypedDict):
    question: str
    messages: Annotated[List[AnyMessage], operator.add]
    documents: List[Document]

# Define Nodes
def retrieve_documents(state: GraphState):
    messages = state.get("messages", [])
    question = state["question"]
    documents = retriever.invoke(f"{get_buffer_string(messages)} {question}")
    return {"documents": documents}

def generate_response(state: GraphState):
    question = state["question"]
    messages = state["messages"]
    documents = state["documents"]
    formatted_docs = "\n\n".join(doc.page_content for doc in documents)
    
    rag_prompt_formatted = RAG_PROMPT.format(context=formatted_docs, conversation=messages, question=question)
    generation = llm.invoke([HumanMessage(content=rag_prompt_formatted)])
    return {"documents": documents, "messages": [HumanMessage(question), generation]}

# Define Graph
graph_builder = StateGraph(GraphState)
graph_builder.add_node("retrieve_documents", retrieve_documents)
graph_builder.add_node("generate_response", generate_response)
graph_builder.add_edge(START, "retrieve_documents")
graph_builder.add_edge("retrieve_documents", "generate_response")
graph_builder.add_edge("generate_response", END)

graph = graph_builder.compile(name="RAG_Graph")

def rag_invoke(question: str):
    result = graph.invoke({"question": question})
    return result["messages"][-1].content