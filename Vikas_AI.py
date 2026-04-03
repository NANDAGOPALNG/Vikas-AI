import os
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Sequence
from operator import add as add_messages
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_core.tools import tool

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite-preview", 
    temperature=0
)


embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)


pdf_path = "Annual_Report_2025.pdf"

if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"PDF file not found: {pdf_path}")

pdf_loader = PyPDFLoader(pdf_path)
try:
    pages = pdf_loader.load()
    print(f"PDF loaded: {len(pages)} pages")
except Exception as e:
    print(f"Error loading PDF: {e}")
    raise

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
pages_split = text_splitter.split_documents(pages)


persist_directory = r"C:\Users\nanda\OneDrive\Desktop\langgraph"
collection_name = "indian_stock_market"

if not os.path.exists(persist_directory):
    os.makedirs(persist_directory)

vectorstore = Chroma.from_documents(
    documents=pages_split,
    embedding=embeddings,
    persist_directory=persist_directory,
    collection_name=collection_name
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})


@tool
def retriever_tool(query: str) -> str:
    """Searches the Stock Market Performance 2024 document for relevant info."""
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant information found in the document."
    
    return "\n\n".join([f"Document {i+1}:\n{d.page_content}" for i, d in enumerate(docs)])

tools = [retriever_tool]
llm_with_tools = llm.bind_tools(tools)


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

def should_continue(state: AgentState):
    last_message = state['messages'][-1]
    return "retriever_agent" if last_message.tool_calls else END

system_prompt = """You are an AI assistant answering questions about 2024 Stock Market Performance.
Use the retriever tool for data and always cite specific parts of the documents."""

def call_llm(state: AgentState) -> AgentState:
    messages = [SystemMessage(content=system_prompt)] + list(state['messages'])
    message = llm_with_tools.invoke(messages)
    return {'messages': [message]}

def take_action(state: AgentState) -> AgentState:
    tool_calls = state['messages'][-1].tool_calls
    results = []
    for t in tool_calls:
        print(f"Executing: {t['name']}")
        # Tool result must be a string for ToolMessage
        result = retriever_tool.invoke(t['args'].get('query', ''))
        results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(result)))
    return {'messages': results}


graph = StateGraph(AgentState)
graph.add_node("llm", call_llm)
graph.add_node("retriever_agent", take_action)

graph.set_entry_point("llm")
graph.add_conditional_edges("llm", should_continue)
graph.add_edge("retriever_agent", "llm")

rag_agent = graph.compile()

def running_agent():
    print("\n=== GEMINI RAG AGENT ===")
    
    while True:
        user_input = input("\nQuestion: ").strip() # .strip() removes accidental spaces
        
        if user_input.lower() in ['exit', 'quit']: 
            break
            
        if not user_input:
            print("⚠️ Please enter a question.")
            continue
            
        result = rag_agent.invoke({"messages": [HumanMessage(content=user_input)]})
        
        last_message = result['messages'][-1]
        raw_content = last_message.content
        
        print("\n=== ANSWER ===")
        if isinstance(raw_content, list):
            clean_answer = "".join(
                [part['text'] for part in raw_content if isinstance(part, dict) and 'text' in part]
            )
            print(clean_answer)
        else:
            print(raw_content)

if __name__ == "__main__":
    running_agent()