import functions_framework
import time

# Register as an HTTP function
@functions_framework.http
def get_vector_context(request):
    """
    Simulates a call to a vector database.
    Accepts a JSON body: {"query": "..."}
    """
    request_json = request.get_json(silent=True)

    if not request_json or "query" not in request_json:
        return ("Missing 'query' in JSON body", 400)

    query = request_json["query"]
    print(f"INFO: Retrieving from vector store for: '{query}'")

    # Simulate I/O delay (like a real DB query)
    time.sleep(1.5) 

    if "policy" in query.lower():
        context = "Internal Policy Doc 45a: All employees are eligible for a 3% bonus in Q4."
    else:
        context = "No relevant internal documents found."

    return {"context": context}