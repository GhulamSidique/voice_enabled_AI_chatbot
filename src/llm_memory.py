import os, dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# setup the hf token
dotenv.load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

# memory class
class Memory:
    def __init__(self):
        self.data = None
        self.chunks = None
        self.embeddings = None
        self.db = None
    
    # data loader
    def data_loader(self, txt_file_path): 
        if not os.path.exists(txt_file_path):
            print("The data file for llm is not present")
            return None
        try:
            loader = TextLoader(txt_file_path, encoding="utf-8")
            self.data = loader.load()
            print("Data has been loaded for llm")
            return self.data
        except Exception as e:
            print(f"Error loading the data from {txt_file_path}: ", e)
            return None
        
    # data chunks
    def chunker(self):
        if not self.data:
            print("No data for chunking")
            return None
        try:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size = 500,
                chunk_overlap = 50
            )
            self.chunks = splitter.split_documents(self.data)
            print(f"{len(self.chunks)} number of chunks have been created")
            return self.chunks
        except Exception as e:
            print("Error while chunking the data: ", e)
            return None
    
    # embedder
    def embedder(self):
        if not self.chunks:
            print("There are no chunks to be embedded")
            return None
        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name = "sentence-transformers/all-MiniLM-L6-v2"
            )
            print("Embedder has been created")
            return self.embeddings
        except Exception as e:
            print("Error during embedding: ", e)
    
    # store embeddings in vector db
    def vectore_dtore(self, db_path):
        if self.embeddings is None or self.chunks is None:
            print("There are no embeddings and chunks to be saved in vector db")
            return None
        try:
            self.db = FAISS.from_documents(self.chunks, self.embeddings)
            self.db.save_local(db_path)
            print(f"Vector db has been saved at {db_path}")
            return self.db
        except Exception as e:
            print("Error while saving data into vector db: ", e)