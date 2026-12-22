
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

# Load environment variables
load_dotenv()

# 1. Create PromptTemplate
prompt = PromptTemplate(
    input_variables=["topic"],
    template="""
    Give a short summary of {topic}.
    Also provide two interesting facts about it.
    """
)

# 2. Create Chat Model
llm = ChatGoogleGenerativeAI(
    temperature=0,
    model="gemini-3.5-flash-lite"
)

# 3. Compose chain
chain = prompt | llm

# 4. Invoke chain
response = chain.invoke({"topic": "LangChain"})

# Print generated text
print("Generated Text:")
if isinstance(response.content, list):
    for item in response.content:
        if item.get("type") == "text":
            print(item["text"])
else:
    print(response.content)
    
# Print response metadata
print("\nResponse Metadata:")
print(response.response_metadata)

# Print token usage
print("\nToken Usage:")
print(response.usage_metadata)

# Print finish reason
print("\nFinish Reason:")
print(response.response_metadata.get("finish_reason"))
