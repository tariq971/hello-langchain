
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

load_dotenv()


def main():
    print("Hello from langchain_course")

    information = """
    Elon Reeve Musk (born June 28, 1971) is an industrialist.
    He is the CEO of Tesla and SpaceX.

    He was born in Pretoria, South Africa.
    He received bachelor's degrees from the University of Pennsylvania.

    In 1995, he co-founded Zip2.
    In 2002, he founded SpaceX.
    He joined Tesla in 2004 and became its CEO in 2008.

    He also co-founded Neuralink and OpenAI.
    In 2022, he acquired Twitter and later renamed it X.
    """

    # 1. Create Summary Template
    summary_template = """
    Give the following information about a person:

    {information}

    Please create:
    1. A short summary.
    2. Two interesting facts about him.
    """

    # 2. Create PromptTemplate
    summary_prompt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template
    )

    # 3. Create Chat Model
    # llm = ChatGoogleGenerativeAI(
    #     temperature=0,
    #     model="gemini-3.5-flash-lite"
    # )
    llm=ChatOllama(temperature=0,model="gemma3:270m")
    
    # 4. Create Chain
    chain = summary_prompt_template | llm

    # 5. Invoke Chain
    response = chain.invoke(
        {"information": information}
    )

    # 6. Print Response
    print("\nGenerated Summary:")
    print(response.content)

    # 7. Print Metadata
    print("\nResponse Metadata:")
    print(response.response_metadata)

    print("\nToken Usage:")
    print(response.usage_metadata)


if __name__ == "__main__":
    main()
