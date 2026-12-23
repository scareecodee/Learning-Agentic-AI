'''
LangServe is a Python library built on FastAPI and 
Pydantic that turns LangChain runnables, chains, and agents into REST APIs
 with automatic schemas, streaming, and a built-in playground
 

Why do we need LangServe?
Suppose you have built a chatbot using LangChain.

chain = prompt | llm | parser
response = chain.invoke({    "question": "What is machine learning?"})


Currently, you can execute this chain from your Python code.

But suppose you want:
- An Android application to use this chatbot.
- A React frontend to communicate with it.
- Your chatbot to be accessible over the internet.

You need an API.

Traditionally, you could write API endpoints using FastAPI manually.

LangServe simplifies this process by automatically exposing LangChain runnables as API endpoints.
'''

import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from dotenv import load_dotenv, find_dotenv
from fastapi import FastAPI
from langserve import add_routes
import uvicorn


load_dotenv()
groq_api_key = os.environ["GROQ_API_KEY"]

llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0,
    api_key=groq_api_key
)
parser = StrOutputParser()

system_template = "Translate the following into {language}:"

prompt_template = ChatPromptTemplate.from_messages([
    ('system', system_template),
    ('user', '{text}')
])

chain = prompt_template | llm | parser


app = FastAPI(
  title="simpleTranslator",
  version="1.0",
  description="A simple API server using LangChain's Runnable interfaces",
)

add_routes(
    app,
    chain,
    path="/chain",  # base url
)

if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)

'''

/chat/invoke	----> Execute chain and get final output
/chat/batch	----> Process multiple inputs
/chat/stream ---->	Stream output progressively

http://localhost:8000/chat/playground/
  Open Playground

'''