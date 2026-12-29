from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch


llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

tools = [TavilySearch()]
agent=create_agent(model=llm,tools=tools)
# tavily search without model , just using tavily

def main():
    print("Hello from Langchain Course!")
    result = agent.invoke({
        "messages": [
            HumanMessage(content="Search for 3 job postings for an AI engineer using LangChain in the Bay Area on LinkedIn and list their details")
        ]
    })

    # # model ne tool ko kya arguments diye
    # for message in result["messages"]:
    #     for call in getattr(message, "tool_calls", []):
    #         print("TOOL CALL:", call["name"], call["args"])

    # final jawab
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()