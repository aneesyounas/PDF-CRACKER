import os
import sys
from dotenv import load_dotenv

# 1. Load environment variables
load_dotenv()

# Ensure Python can find your 'src' folder
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

import chainlit as cl
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from src.graph import create_graph

# Global variable to keep the database in memory
vector_db = None

@cl.on_chat_start
async def start():
    """Triggered when the user opens the chat."""
    global vector_db
    vector_db = None 
    
    # Check for Groq Key
    if not os.getenv("GROQ_API_KEY"):
        await cl.Message(content="❌ Error: GROQ_API_KEY not found in .env").send()
        return

    files = None
    while files is None:
        files = await cl.AskFileMessage(
            content="Welcome to PDF CRACKER! Upload a PDF.", 
            accept=["application/pdf"],
            max_size_mb=250
        ).send()
    
    await process_file(files[0])

async def process_file(file: cl.File):
    """Handles PDF processing using local CPU embeddings."""
    global vector_db
    
    status_msg = cl.Message(content=f"⚙️ Extracting text from `{file.name}`...")
    await status_msg.send()

    try:
        # 1. Load the PDF
        loader = PyPDFLoader(file.path)
        documents = loader.load()

        # 2. Split into chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        splits = text_splitter.split_documents(documents)

        # 3. Use FREE local embeddings (Runs on your laptop, no API cost)
        status_msg.content = "🔢 Generating vector embeddings (Local)..."
        await status_msg.update()
        
        embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={'local_files_only': True}
)
        
        # 4. Store in ChromaDB
        vector_db = Chroma.from_documents(
            documents=splits, 
            embedding=embeddings
        )

        # 5. Create the Agentic Graph
        retriever = vector_db.as_retriever(search_kwargs={"k": 3})
        agent_graph = create_graph(retriever)
        
        cl.user_session.set("graph", agent_graph)
        
        status_msg.content = f"✅ `{file.name}` is ready! Ask me anything."
        await status_msg.update()

    except Exception as e:
        status_msg.content = f"❌ Error: {str(e)}"
        await status_msg.update()

@cl.on_message
async def main(message: cl.Message):
    """Handles the chat messages."""
    graph = cl.user_session.get("graph")
    
    if not graph:
        await cl.Message(content="⚠️ Please upload a PDF first!").send()
        return

    # Use a generic thinking message
    msg = cl.Message(content="")
    await msg.send()
    
    # Run the Graph (Llama 3 via Groq)
    inputs = {"question": message.content}
    result = await graph.ainvoke(inputs)
    
    msg.content = result.get("generation", "I couldn't find an answer.")
    await msg.update()