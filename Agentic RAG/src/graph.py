from langgraph.graph import END, StateGraph
import os
from langchain_groq import ChatGroq
from src.state import AgentState

def retrieve(state: AgentState, retriever):
    question = state["question"]
    docs = retriever.invoke(question)
    return {"documents": docs, "question": question}

def generate(state: AgentState):
    llm = ChatGroq(
    model="llama-3.3-70b-versatile", 
    temperature=0,
    groq_api_key=os.getenv("GROQ_API_KEY")
)
    context = "\n".join([d.page_content for d in state["documents"]])
    prompt = f"Answer the question: {state['question']} based only on: {context}"
    response = llm.invoke(prompt)
    return {"generation": response.content}

def create_graph(retriever):
    workflow = StateGraph(AgentState)
    
    workflow.add_node("retrieve", lambda state: retrieve(state, retriever))
    workflow.add_node("generate", generate)
    
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)
    
    return workflow.compile()