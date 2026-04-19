from langchain_community.tools import DuckDuckGoSearchRun
import os
from langchain_openai import ChatOpenAI

os.environ["OPENAI_API_KEY"] = "sk-..."

model = ChatOpenAI(model="gpt-4.1")
search = DuckDuckGoSearchRun()

result = search.invoke("Obama's first name?")
print(result)