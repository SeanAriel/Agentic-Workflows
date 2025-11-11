from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
FLASH_MODEL = "gemini-2.5-flash"
PRO_MODEL = "gemini-2.5-pro"

router_llm = ChatGoogleGenerativeAI(
    model=PRO_MODEL,
    google_api_key=GOOGLE_API_KEY,
    max_retries=0
)

llm = ChatGoogleGenerativeAI(
    model=FLASH_MODEL,
    google_api_key=GOOGLE_API_KEY,
    max_retries=0
)

class RouteQuery(BaseModel):
    """Route a user query to the correct department."""
    route: Literal["pricing", "technical", "general"] = Field(
        ...,
        description="The department to route the query to. One of 'pricing', 'technical', or 'general'."
    )


def route_query(state):
    """Determine which chain to use based on the route."""
    route = state["route_query"].route
    input_text = state["input"]

    if route == "pricing":
        return pricing_chain.invoke({"input": input_text})
    elif route == "technical":
        return tech_support_chain.invoke({"input": input_text})
    else:
        return general_chain.invoke({"input": input_text})

router_prompt_template = """
You are an expert at routing a user's question to the correct department.
Based on the user's question, route them to 'pricing', 'technical', or 'general'.

Here are some examples:
- "How much does it cost?" -> "pricing"
- "My app is crashing with error 500." -> "technical"
- "What's the weather today?" -> "general"
- "Do you have an enterprise plan?" -> "pricing"
- "I can't log in." -> "technical"

User question:
{input}
"""

pricing_prompt = ChatPromptTemplate.from_template(
    "You are a pricing assistant. You ONLY answer questions about pricing, subscriptions, and plans. "
    "Politely decline to answer anything else. Question: {input}"
)

tech_support_prompt = ChatPromptTemplate.from_template(
    "You are a technical support expert. You help users with setup, "
    "troubleshooting, and error codes. Be detailed and clear. Question: {input}"
)

general_prompt = ChatPromptTemplate.from_template(
    "You are a general assistant. Answer the user's question. Question: {input}"
)

pricing_chain = pricing_prompt | llm | StrOutputParser()
tech_support_chain = tech_support_prompt | llm | StrOutputParser()
general_chain = general_prompt | llm | StrOutputParser()

router_prompt = ChatPromptTemplate.from_template(router_prompt_template)
router_chain = router_prompt | router_llm.with_structured_output(RouteQuery)

# Build the full agent chain
full_agent_chain = (
    {
        "route_query": router_chain,
        "input": RunnablePassthrough()
    }
    | RunnableLambda(route_query)
)

response = full_agent_chain.invoke({"input": "How much is the enterprise subscription?"})
print(response)

# response = full_agent_chain.invoke({"input": "I keep getting a 404 error when I try to reset my password."})
# print(response)

# response = full_agent_chain.invoke({"input": "Who won the world series last year?"})
# print(response)