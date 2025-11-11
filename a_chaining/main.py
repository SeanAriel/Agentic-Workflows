import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import logging
logging.getLogger('grpc._plugin_wrapping').setLevel(logging.CRITICAL)

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
FLASH_MODEL = "gemini-2.5-flash"
PRO_MODEL = "gemini-2.5-pro"

model = ChatGoogleGenerativeAI(
    model=FLASH_MODEL,
    google_api_key=GOOGLE_API_KEY,
    max_retries=0
)
prompt_extract = ChatPromptTemplate.from_template(
   "Extract the technical specifications from the following text:\n\n{input}"
)
prompt_transform = ChatPromptTemplate.from_template(
   "Transform the following specifications into a JSON object with 'cpu', 'memory', and 'storage' as keys:\n\n{input}"
)
extraction_chain = prompt_extract | model | StrOutputParser()
transform_chain = prompt_transform | model | StrOutputParser()

full_chain = extraction_chain | transform_chain

output = full_chain.invoke({"input": "The new laptop model features a 3.5 GHz octa-core processor, 16GB of RAM, and a 1TB NVMe SSD."})
print(output)
print(type(output))