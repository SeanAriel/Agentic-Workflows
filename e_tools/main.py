import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
FLASH_MODEL = "gemini-2.5-flash"
PRO_MODEL = "gemini-2.5-pro"


llm = ChatGoogleGenerativeAI(
    model=FLASH_MODEL,
    google_api_key=GOOGLE_API_KEY,
    max_retries=0
)

# Define tool schemas
class StockPriceTIKR(BaseModel):
    """Schema for stock price lookup"""
    ticker: str = Field(description="Stock ticker symbol, example: GOOG")

# Define tools
@tool(args_schema=StockPriceTIKR)
def get_stock_price(ticker: str) -> str:
    """Gets the current stock price for a given ticker symbol."""
    print(f"🔍 Fetching stock price for {ticker}...")
    import random
    price = round(random.uniform(10.0, 1000.0), 2)
    return f"The current price of {ticker} is ${price}"

tools = [get_stock_price]

system_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. You have access to stock price. Use the appropriate tools to help users with their requests."),
    ("placeholder", "{messages}")
])

agent_executor = create_react_agent(
    llm, 
    tools,
    prompt=system_prompt
)

query = "What's the current stock price of AAPL?"
response = agent_executor.invoke({"messages": [HumanMessage(content=query)]})
final_message = response["messages"][-1].content
print(final_message)
