import os, re, nest_asyncio
from langchain_community.document_loaders import SitemapLoader
from langchain_core.documents import Document

# Required for SitemapLoader to run in certain environments (like Jupyter or VS Code)
nest_asyncio.apply()

# class for scraping and saving cleaned data
class DataScraper:
    def __init__(self):
        os.environ["USER_AGENT"] = "Mozilla/5.0"
        self.load_raw = None
        self.save_raw_data = r"C:\Users\admin\Desktop\rag\ml\voice-enabled_AI_agent\data\raw_data.txt"

        self.cleaned_raw = []
        self.save_cleaned_data = r"C:\Users\admin\Desktop\rag\ml\voice-enabled_AI_agent\data\cleaned_data.txt"

    # scrap the data from website
    def web_scraper(self, web_url):
        # check if the data is already scraped
        if os.path.exists(self.save_raw_data):
            print(f"The data has already been extracted and saved at {self.save_raw_data}")
            return None
        print(f"Scraping data from {web_url}")
        # web loader
        loader = SitemapLoader(web_path=web_url, continue_on_failure=True)
        # skip the pdfs present in website
        loader.url_filter = lambda url : not url.endswith(".pdf")
        # try scraping the data
        try:
            self.load_raw = loader.load()
            print("The raw data has been scraped")
            return self.load_raw
        except Exception as e:
            print(f"Error while loading the data from website {web_url}")
            return None
    
    # clean the raw data
    def raw_cleaner(self):
        if os.path.exists(self.save_raw_data):
            print("Raw data is present and ready to be cleaned")
            print("Cleaning the raw data .....")
            try:
                with open (self.save_raw_data, "r", encoding="utf-8") as raw_file:
                    # for raw_doc in raw_file:
                    content = raw_file.read()
                    text =re.sub(r"\s+", " ", content).strip()
                    # self.cleaned_raw.append(self.load_raw(page_content = text, metadata = raw_doc.metadata))
                    doc = Document(page_content=text)
                    self.cleaned_raw.append(doc)
                print(f"The raw data file has been cleaned")
                return self.cleaned_raw
            except Exception as e:
                print("Error while cleaning the raw data: ", e)
                # return None

    # data saver
    def data_saver(self):
        # if not os.path.exists(self.save_raw_data):
        if self.load_raw and not os.path.exists(self.save_raw_data):
            try:
                with open(self.save_raw_data, "w", encoding="utf-8") as raw_file:
                    for raw_doc in self.load_raw:
                        raw_file.write(raw_doc.page_content + "\n")
                print(f"Raw data has been saved at {self.save_raw_data}")
            except Exception as e:
                print(f"Error while saving the raw data: ", e)
        elif os.path.exists(self.save_raw_data):
            print(f"Raw data already exists at {self.save_raw_data}")

        if self.cleaned_raw and not os.path.exists(self.save_cleaned_data):
            print("Saving the cleaned data .....")
            try:
                os.makedirs(os.path.dirname(self.save_cleaned_data), exist_ok=True)
                with open(self.save_cleaned_data, "w", encoding="utf-8") as clean_file:
                    for clean_doc in self.cleaned_raw:
                        clean_file.write(clean_doc.page_content + "\n")
                print(f"The cleaned data has been saved at location {self.save_cleaned_data}")
            except Exception as e:
                print(f"Error while saving the raw data: ", e)
        else:
            print(f"The cleaned data is present at location {self.save_cleaned_data}")
                
