import streamlit as st
from rag_engine import RAGEngine
import os

# Set page title and layout
st.set_page_config(
    page_title="My RAG Chatbot",
    layout="wide"
)

# Main title
st.title("🤖 RAG Question Answering")
st.write("Upload a document and ask questions! The AI will find answers in your document.")

# Initialize RAG engine (only once)
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = RAGEngine()

rag = st.session_state.rag_engine

# ============= SIDEBAR: Upload Document =============
with st.sidebar:
    st.header("📄 Step 1: Upload Document")
    st.write("Upload a .txt file (or .pdf later)")
    
    uploaded_file = st.file_uploader(
        "Choose a text file",
        type="txt"
    )
    
    if uploaded_file:
        # Save uploaded file to data folder
        file_path = "data/uploaded_doc.txt"
        os.makedirs("data", exist_ok=True)
        
        with open(file_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        
        st.info(f"✅ File uploaded: {uploaded_file.name}")
        
        # Process button
        if st.button("🚀 Process Document", key="process"):
            with st.spinner("⏳ Processing document (this may take 1-2 minutes)..."):
                try:
                    # Step 1: Read document
                    documents = rag.load_documents(file_path)
                    
                    # Step 2: Store in database
                    rag.setup_vector_db(documents)
                    
                    # Step 3: Create QA system
                    rag.create_qa_chain()
                    
                    st.success("✅ Document processed successfully! Now ask questions below.")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

# ============= MAIN: Ask Questions =============
st.header("💬 Step 2: Ask Questions")
st.write("Type your question below. The AI will search your document for answers.")

# Text input for question
question = st.text_input(
    "Your question:",
    placeholder="Example: What is this document about?"
)

# If user typed a question
if question:
    with st.spinner("🤔 Thinking..."):
        try:
            answer = rag.answer_question(question)
            
            # Display answer in a nice box
            st.markdown("### 📝 Answer:")
            st.markdown(f"> {answer}")
            
        except Exception as e:
            st.error(f"❌ Error getting answer: {str(e)}\n\nMake sure Ollama is running!")

# ============= EXAMPLES =============
st.divider()
st.subheader("💡 Example Questions")
st.markdown("""
- What is this document about?
- Summarize the main points
- What are the key findings?
- Explain the introduction
- List all important concepts
""")

# ============= HELP =============
st.divider()
with st.expander("❓ Help & Troubleshooting"):
    st.markdown("""
    **Make sure Ollama is running:**
    Open Command Prompt and type: `docker ps`
    You should see "ollama" in the list.
    
    **If you get "Connection refused":**
    1. Open Command Prompt
    2. Type: `docker run -d -v ollama:/root/.ollama -p 11434:11434 --name ollama ollama/ollama`
    3. Wait 10 seconds
    4. Refresh the app
    
    **Large files may take longer to process**
    Be patient! First time processing takes time.
    """)