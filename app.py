import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)

# ------------------------
# Research Agent
# ------------------------

research_prompt = ChatPromptTemplate.from_template("""
You are a Research Agent.

Collect important facts.

Question:

{question}

Return concise bullet points.
""")

research_chain = research_prompt | llm

# ------------------------
# Writer Agent
# ------------------------

writer_prompt = ChatPromptTemplate.from_template("""
You are a Writer Agent.

Using the research notes below,
write a detailed report.

Research Notes:

{notes}
""")

writer_chain = writer_prompt | llm

print("===== Multi-Agent System =====")

while True:

    question = input("\nAsk Question (type exit): ")

    if question.lower() == "exit":
        break

    print("\nResearch Agent Working...")

    research = research_chain.invoke(
        {
            "question": question
        }
    )

    notes = research.content

    print("\nResearch Completed\n")

    print(notes)

    print("\nWriter Agent Working...\n")

    report = writer_chain.invoke(
        {
            "notes": notes
        }
    )

    print("Final Report\n")

    print(report.content)