import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
FLASH_MODEL = "gemini-2.5-flash"

llm = ChatGoogleGenerativeAI(
    model=FLASH_MODEL,
    google_api_key=GOOGLE_API_KEY,
    max_retries=0
)


# Context Retrieval Functions
def get_vector_context(query: str) -> str:
    """Retrieve context from vector store based on query."""
    import time
    time.sleep(3)
    print(f"\n INFO: Retrieving from vector store for: '{query}'")

    # Simulating a DB lookup
    if "policy" in query.lower():
        return "Internal Policy Doc 45a: All employees are eligible for a 3% bonus in Q4."
    return "No relevant internal documents found."


def get_web_search_context(query: str) -> str:
    """Retrieve context from web search based on query."""
    import time
    time.sleep(3)
    print(f"\n INFO: Searching web for: '{query}'")

    # Simulating a web search
    if "bonus" in query.lower():
        return "Public News Article: Tech companies are expected to give an average 3-5% bonus this year."
    return "No relevant web results found."


# Prompt Template
synthesis_prompt = ChatPromptTemplate.from_template(
    """You are a helpful assistant.
Answer the user's question based on the two sources of context provided.

User Question:
{question}

Internal Policy Context:
{vector_context}

Public Web Context:
{web_context}

Final Answer:"""
)


# Build the Chain with Parallel Retrieval
parallel_retrieval = RunnableParallel(
    question=lambda x: x["question"],
    vector_context=lambda x: get_vector_context(x["question"]),
    web_context=lambda x: get_web_search_context(x["question"])
)

full_chain = (
    parallel_retrieval
    | synthesis_prompt
    | llm
    | StrOutputParser()
)


final_answer = full_chain.invoke({"question": "What is the employee bonus policy?"})
print(f"\n{final_answer}")