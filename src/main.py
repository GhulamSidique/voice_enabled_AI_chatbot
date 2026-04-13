import os 
from data_scraper_tool import DataScraper
from llm_memory import Memory
from chat_llm import LLM

def main():
    # web scraping
    scraper = DataScraper()
    site_url = "https://www.sunmarke.com/sitemap.xml"
    scraper.web_scraper(site_url)
    scraper.raw_cleaner()
    scraper.data_saver()
    
    # llm memory part
    memory = Memory()
    file_path = r"C:\Users\admin\Desktop\rag\ml\voice-enabled_AI_agent\data\cleaned_data.txt"
    memory.data_loader(file_path)
    memory.chunker()
    memory.embedder()
    db_path = r"C:\Users\admin\Desktop\rag\ml\voice-enabled_AI_agent\vectorstore\faiss_db"
    memory.vectore_dtore(db_path)

    # if data:
    #     print(data[0].page_content[:1000])

    # for llm
    llm = LLM()
    llm.llm_setup()
    llm.prompt_setup()
    llm.qa_chain()
    llm.ask_llm()

if __name__ == "__main__":
    main()