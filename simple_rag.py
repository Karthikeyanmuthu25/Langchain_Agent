# ============================================
# WINDOWS COMPATIBILITY FIX
# ============================================
# Creates fake 'pwd' module to fix Windows bug
import sys
import types
pwd = types.ModuleType('pwd')
sys.modules['pwd'] = pwd

"""
🤖 DAY 1: SIMPLE RAG SYSTEM (WINDOWS VERSION)
==============================================
Author: Karthikeyan
Date: March 18, 2025

This program:
1. Loads a PDF document
2. Splits it into chunks
3. Creates embeddings (text → numbers)
4. Stores in vector database
5. Answers questions about the document

Requirements:
- document.pdf in same folder
- .env file with API keys
"""

# ============================================
# IMPORTS
# ============================================
print("📚 Loading libraries...")

import os
from dotenv import load_dotenv

# LangChain components
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain_anthropic import ChatAnthropic

# Load API keys from .env file
load_dotenv()

print("✅ Libraries loaded!\n")

# ============================================
# CONFIGURATION
# ============================================

# PDF file to process
PDF_FILE = "document.pdf"

# Chunking settings
CHUNK_SIZE = 800        # Characters per chunk
CHUNK_OVERLAP = 100     # Overlap between chunks

# Retrieval settings
TOP_K_CHUNKS = 5        # How many chunks to retrieve

# LLM settings
TEMPERATURE = 0         # 0 = factual, 1 = creative

# ============================================
# STEP 1: LOAD PDF
# ============================================
print(f"📄 Loading PDF: {PDF_FILE}")

try:
    loader = PyPDFLoader(PDF_FILE)
    documents = loader.load()
    print(f"✅ Loaded {len(documents)} pages")
    print(f"📖 Preview: {documents[0].page_content[:150]}...\n")
except FileNotFoundError:
    print(f"❌ ERROR: {PDF_FILE} not found!")
    print("Please add a PDF file named 'document.pdf' to this folder.")
    exit(1)
except Exception as e:
    print(f"❌ ERROR loading PDF: {e}")
    exit(1)

# ============================================
# STEP 2: SPLIT INTO CHUNKS
# ============================================
print("✂️  Splitting into chunks...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    length_function=len,
)

chunks = splitter.split_documents(documents)

print(f"✅ Created {len(chunks)} chunks")
print(f"📝 Example chunk:\n{chunks[0].page_content[:200]}...\n")

# ============================================
# STEP 3: CREATE EMBEDDINGS & VECTOR STORE
# ============================================
print("🔢 Creating vector database...")
print("⏳ This takes 30-60 seconds (creating embeddings)...\n")

try:
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )

    print("✅ Vector database created!\n")
    
except Exception as e:
    print(f"❌ ERROR creating embeddings: {e}")
    print("\nPossible issues:")
    print("- Check your OPENAI_API_KEY in .env file")
    print("- Check your internet connection")
    print("- Check you have credits in your OpenAI account")
    exit(1)

# ============================================
# STEP 4: CREATE QA SYSTEM
# ============================================
print("🔗 Setting up Q&A system...")

try:
    # Initialize Claude with CORRECT model name
    llm = ChatAnthropic(
        model="claude-haiku-4-5-20251001",  # ✅ Current working model
        temperature=TEMPERATURE
    )

    # Create retriever
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": TOP_K_CHUNKS}
    )

    # Create QA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )

    print("✅ Q&A system ready!\n")
    
except Exception as e:
    print(f"❌ ERROR setting up QA system: {e}")
    print("\nPossible issues:")
    print("- Check your ANTHROPIC_API_KEY in .env file")
    print("- Model name may have changed - check Anthropic docs")
    exit(1)

# ============================================
# STEP 5: TEST WITH SAMPLE QUESTIONS
# ============================================
print("="*60)
print("🎉 RAG SYSTEM IS READY!")
print("="*60)
print()

test_questions = [
    "What is the main topic of this document?",
    "Can you summarize the key points?",
]

for i, question in enumerate(test_questions, 1):
    print(f"\n{'='*60}")
    print(f"Question {i}: {question}")
    print(f"{'='*60}\n")
    
    try:
        # Get answer
        result = qa_chain({"query": question})
        
        # Print answer
        print(f"💬 ANSWER:")
        print(f"{result['result']}\n")
        
        # Print sources
        print(f"📚 SOURCES USED:")
        for j, doc in enumerate(result['source_documents'][:3], 1):
            page = doc.metadata.get('page', 'Unknown')
            preview = doc.page_content[:100].replace('\n', ' ')
            print(f"  {j}. Page {page}: {preview}...")
        
        print()
        
    except Exception as e:
        print(f"❌ Error answering question: {e}\n")

# ============================================
# STEP 6: INTERACTIVE MODE
# ============================================
print("\n" + "="*60)
print("💡 INTERACTIVE MODE - Ask Your Own Questions!")
print("="*60)
print("Type 'quit' or 'exit' to stop\n")

while True:
    # Get user question
    user_question = input("❓ Your question: ").strip()
    
    # Check if user wants to quit
    if user_question.lower() in ['quit', 'exit', 'q', '']:
        print("\n👋 Goodbye!\n")
        break
    
    # Get answer
    print("\n🤔 Thinking...\n")
    
    try:
        result = qa_chain({"query": user_question})
        
        print(f"💬 ANSWER:")
        print(f"{result['result']}\n")
        
        print(f"📚 SOURCES:")
        for j, doc in enumerate(result['source_documents'][:2], 1):
            page = doc.metadata.get('page', 'Unknown')
            print(f"  {j}. Page {page}")
        
        print()
        
    except Exception as e:
        print(f"❌ Error: {e}\n")

print("✅ Session complete!")
print("💾 Your vector database is saved in 'chroma_db' folder")
print("🔄 Run this script again to use the same database (faster!)\n")