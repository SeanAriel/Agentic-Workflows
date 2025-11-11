import functions_framework

_synthesis_chain = None

def get_synthesis_chain():
    global _synthesis_chain
    if _synthesis_chain is not None:
        return _synthesis_chain

    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_google_vertexai import ChatVertexAI

    model = ChatVertexAI(model="gemini-2.5-flash", location="us-central1")
    prompt = ChatPromptTemplate.from_template(
        """Answer the user's question based on the context.
        Question: {query}
        Context 1: {vector_context}
        Context 2: {web_context}
        Answer:
        """
    )
    _synthesis_chain = prompt | model | StrOutputParser()
    return _synthesis_chain

@functions_framework.http
def synthesize_answer(request):
    """
    This is the GCP Cloud Function entrypoint.
    It gets data from the Cloud Workflow and runs our LangChain chain.
    """
    try:
        request_json = request.get_json(silent=True) or {}
        input_data = {
            "query": request_json.get("query"),
            "vector_context": request_json.get("vector_context"),
            "web_context": request_json.get("web_context"),
        }

        chain = get_synthesis_chain()
        response_text = chain.invoke(input_data)
        return {"answer": response_text}
    except Exception as e:
        return (f"Error: {e}", 500)