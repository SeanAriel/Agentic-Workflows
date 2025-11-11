from vertexai import agent_engines # The deployment SDK

MY_REFLECTION_AGENT = "projects/564212682589/locations/us-central1/reasoningEngines/4728792802878554112"
agent = agent_engines.get(MY_REFLECTION_AGENT)
response = agent.query(task="the impact of AI on renewable energy")
print(response)

