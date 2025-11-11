"""Agent class that can be tested locally or deployed to Vertex AI Agent Engine."""
import os
from typing import Any, Dict, List, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import StateGraph, END
from langchain_google_vertexai import ChatVertexAI
import vertexai
from vertexai import agent_engines

# --- Setup ---
PROJECT_ID = "bionic-ventures"
LOCATION = "us-central1"
STAGING_BUCKET = "gs://sean_ai"
MODEL = "gemini-1.5-flash"  # gemini-1.5-flash gemini-2.5-flash

# Initialize Vertex AI (only needed for local testing or deployment)
vertexai.init(project=PROJECT_ID, location=LOCATION, staging_bucket=STAGING_BUCKET)

# 1. DEFINE YOUR STATE AND NODES
class AgentState(TypedDict):
    task: str
    generation: str
    messages: List[BaseMessage]

def generator_node(state: AgentState):
    """Node that generates a response using the LLM."""
    print("Agent Engine: Calling Generator Node")
    try:
        # Use a valid model name - gemini-1.5-flash is widely available
        model = ChatVertexAI(model="gemini-2.5-flash")
        response = model.invoke(state['messages'])
        
        # Ensure we extract content properly
        if hasattr(response, 'content'):
            content = response.content
        else:
            content = str(response)
        
        if content is None:
            content = "No response generated"
        
        # Ensure we always return a dict matching AgentState
        result = {
            "generation": str(content),  # Ensure it's a string
            "messages": state['messages'] + [response]
        }
        return result
    except Exception as e:
        # Always return a dict, even on error
        print(f"Error in generator_node: {e}")
        import traceback
        traceback.print_exc()
        return {
            "generation": f"Error: {str(e)}",
            "messages": state.get('messages', [])
        }

# 2. WRAP YOUR APP IN THE REQUIRED CLASS
class MyLangGraphAgent:
    """A custom LangGraph agent deployable to Vertex AI Agent Engine."""
    
    def __init__(self):
        """Called once at deployment time (cold start)."""
        print("Initializing MyLangGraphAgent...")
        self.app = self._build_graph()

    def _build_graph(self):
        """Builds and compiles the LangGraph application."""
        builder = StateGraph(AgentState)
        builder.add_node("generate", generator_node)
        builder.set_entry_point("generate")
        builder.add_edge("generate", END)  # Simple 1-step graph for this example
        
        # IMPORTANT: You'd paste your full reflection graph logic here
        
        return builder.compile()

    def set_up(self) -> None:
        """
        Called before each query. Use to init clients or connections.
        In our case, the graph is already compiled, so we pass.
        """
        print("Running set_up...")
        pass

    def query(self, task: str) -> Dict[str, Any]:
        """
        The main entrypoint for the deployed agent.
        This method signature MUST match what the user will input.
        """
        print(f"Received query: {task}")
        
        # Format the input to match our AgentState
        initial_state = {
            "task": task,
            "generation": "",
            "messages": [HumanMessage(content=f"Your task: {task}")]
        }
        
        # Invoke the graph
        # Note: We use .invoke() for a final answer, not .stream()
        final_state = self.app.invoke(initial_state)
        
        # Return the final, user-facing response
        return {"response": final_state.get("generation", "Error: No generation found.")}


if __name__ == "__main__":
    print("Starting deployment to Vertex AI Agent Engine...")
    
    # This command packages your class, its dependencies, and deploys it.
    # It can take 10-20 minutes.
    remote_agent = agent_engines.create(
        MyLangGraphAgent(),
        display_name="My Reflection Agent",
        # Automatically captures dependencies, but good to be explicit
        requirements=[
            "langgraph",
            "langchain-core",  # Required for BaseMessage, HumanMessage
            "langchain-google-vertexai",
            "langchain-openai",
            "cloudpickle==2.2.0",  # Pin to compatible version to avoid serialization errors
            # "pydantic==2.11.7",
            # "vertexai",
            # "google-cloud-aiplatform",
        ],
        # Ensure local source package is available at runtime
        # Add the 'agentic' folder so 'agentic.reflection_agent' can be imported
        # extra_packages=["/Users/seanariel/Desktop/APPS/SeanAI/agentic"],
        description="An agent that writes and reflects on its own work.",
    )
    
    print(remote_agent)
    print(f"Deployment complete. Agent ID: {remote_agent.name}")
    print(f"You can now query your agent at its endpoint.")
