import os, dotenv, traceback
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains.retrieval_qa.base import RetrievalQA
from langchain_huggingface.embeddings import HuggingFaceEmbeddings

# setup the hf token
dotenv.load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
# load the db
DB_PATH = r"C:\Users\admin\Desktop\rag\ml\voice-enabled_AI_agent\vectorstore\faiss_db"
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local(DB_PATH, embedding_model, allow_dangerous_deserialization=True)


# embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
# db = FAISS.load_local(DB_PATH,embedding_model,allow_dangerous_deserialization=True)

# class to chat llm
class LLM:
    def __init__(self):
        self.llm = None
        self.prompt = None
        self.chain = None
        self.resp = None

    # class to create an llm
    def llm_setup(self):
        try:
            self.llm = HuggingFaceEndpoint(
            repo_id="zai-org/GLM-5.1",
            # task="conversational",
            max_new_tokens=512,
            temperature=0.5,
            huggingfacehub_api_token=os.getenv("HF_TOKEN")
            )
            self.llm = ChatHuggingFace(llm=self.llm)
            print("LLm has been setup")
            return self.llm
        except Exception as e:
            print("Error while setting llm: ", e)
            return None
    
    # setup the prompt
    def prompt_setup(self):
        try:
            CUSTOM_PROMPT="""
            Usse the pieces of information provided in the context to answer the user's question.
            If in any case you doo not know the exact answer, just say you do not know the answer.
            Do not provide aanything out of the context
            
            Context: {context}
            Question: {question}
            
            Start the answer directly and avoid the small taks please.
            Answer:
            """
            self.prompt = PromptTemplate(
                template=CUSTOM_PROMPT,
                input_variables=["context", "question"])
            print("prompt has been setup")
            return self.prompt
        except Exception as e:
            print("Error while setting prompt: ", e)
            return None
        
    # qa chain

    def qa_chain(self): # Pass the db here
        if self.llm is None:
            print("Error: self.llm is None.")
            return None
        if self.prompt is None:
            print("Error: self.prompt is None.")
            return None
        if db is None:
            print("Error: Global 'db' variable is None. Check FAISS loading.")
            return None
        try:
            self.chain = RetrievalQA.from_chain_type(
                llm=self.llm, # Use the already setup llm
                chain_type="stuff",
                retriever=db.as_retriever(search_kwargs={"k": 3}),
                return_source_documents=True,
                chain_type_kwargs={"prompt": self.prompt}
            )
            print("QA chain has been setup")
            return self.chain
        except Exception as e:
            print(f"Error while setting QA chain: {e}")
            return None

    def ask_llm(self):
        if self.chain is None:
            print("Error: QA chain is not initialized.")
            return
        question = input("Ask: ")
        try:
            print("DEBUG: invoking...")
            result = self.chain.invoke({"query": question})
            print("RAW RESULT:", result)
            if result is None:
                print("❌ Chain returned None")
                return
            print("Response:", result["result"])
        except Exception as e:
            traceback.print_exc()