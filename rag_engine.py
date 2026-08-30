from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain.chains import RetrievalQA

class RAGEngine:
    def __init__(self):
        print("🔄 Connecting to Ollama models...")
        
        # This connects to Ollama running in Docker
        # localhost:11434 = Your computer, port 11434
        self.embeddings = OllamaEmbeddings(
            model="nomic-embed-text",
            base_url="http://localhost:11434"
        )
        
        # self.llm = OllamaLLM(
        #     model="mistral",
        #     base_url="http://localhost:11434"
        # )
        self.llm = OllamaLLM(
            model="orca-mini",
            base_url="http://localhost:11434"
        )
        
        self.vector_db = None
        self.qa_chain = None
        print("✅ Connected to Ollama!")
    
    def load_documents(self, file_path):
        """
        Step 1: Read the document file
        Input: Path to text file
        Output: All text from file
        """
        print(f"📖 Reading document: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            documents = f.read()
        print(f"✅ Loaded {len(documents)} characters")
        return documents
    
    def setup_vector_db(self, documents):
        """
        Step 2: Break document into small pieces and store in database
        
        Why break into pieces?
        - Easy to search
        - Fast to find relevant parts
        - Saves memory
        """
        print("⚙️ Processing documents...")
        
        # Break text into 500 character chunks
        # 50 character overlap = same text in 2 chunks (helps find things)
        text_splitter = CharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        chunks = text_splitter.split_text(documents)
        
        print(f"📦 Created {len(chunks)} chunks from document")
        
        # Convert chunks to numbers (embeddings) and store in Chroma
        print("🔢 Converting text to numbers (embeddings)...")
        self.vector_db = Chroma.from_texts(
            texts=chunks,
            embedding=self.embeddings,
            persist_directory="./chroma_db"  # Save here
        )
        
        print("✅ Document stored in vector database!")
    
    def create_qa_chain(self):
        """
        Step 3: Create the question-answering system
        
        How it works:
        1. User asks question
        2. Find 3 most similar chunks
        3. Send those chunks + question to AI
        4. AI reads chunks and answers
        """
        print("🤖 Creating question-answering system...")
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vector_db.as_retriever(
                search_kwargs={"k": 3}  # Find top 3 similar chunks
            ),
            return_source_documents=True
        )
        
        print("✅ Ready to answer questions!")
    
    def answer_question(self, question):
        """
        Step 4: Answer a question
        Input: User's question
        Output: AI's answer based on document
        """
        if not self.qa_chain:
            return "⚠️ Please upload and process a document first!"
        
        print(f"\n🔍 Searching for: {question}")
        result = self.qa_chain.invoke({"query": question})
        
        return result['result']