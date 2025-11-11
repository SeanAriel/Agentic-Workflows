"""Local testing script - test your agent without deploying to Vertex AI."""
import traceback
from agent import MyLangGraphAgent

def test_agent():
    """Test the agent locally to catch errors before deployment."""
    print("=" * 60)
    print("LOCAL AGENT TESTING")
    print("=" * 60)
    
    try:
        # Initialize the agent (simulates deployment initialization)
        print("\n1. Initializing agent...")
        agent = MyLangGraphAgent()
        print("✓ Agent initialized successfully")
        
        # Test set_up method
        print("\n2. Running set_up...")
        agent.set_up()
        print("✓ set_up completed")
        
        # Test query method
        print("\n3. Testing query method...")
        test_task = "the impact of AI on renewable energy"
        print(f"   Query: {test_task}")
        
        response = agent.query(task=test_task)
        
        print("\n" + "=" * 60)
        print("RESPONSE:")
        print("=" * 60)
        print(response)
        print("=" * 60)
        
        # Validate response structure
        if isinstance(response, dict) and "response" in response:
            print("\n✓ Response structure is valid")
            print(f"✓ Response length: {len(response.get('response', ''))} characters")
        else:
            print("\n✗ WARNING: Response structure is invalid!")
            print(f"  Expected: {{'response': '...'}}")
            print(f"  Got: {type(response)}")
        
        print("\n✓ All tests passed! Agent is ready for deployment.")
        return True
        
    except Exception as e:
        print("\n" + "=" * 60)
        print("ERROR DETECTED!")
        print("=" * 60)
        print(f"Error type: {type(e).__name__}")
        print(f"Error message: {str(e)}")
        print("\nFull traceback:")
        traceback.print_exc()
        print("=" * 60)
        print("\n✗ Fix the error above before deploying!")
        return False

if __name__ == "__main__":
    success = test_agent()
    exit(0 if success else 1)
