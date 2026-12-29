"""
Working with LLMs LangChain V.1
Multiple providers, configuration, streaming, and cost optimization
"""

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
import os

load_dotenv()


def demo_init_chat_model():
    chat_model = init_chat_model(
        model="gpt-4o-mini",
        # model_provider="openai",
        temperature=0.7,
        streaming=True,
        max_retries=3,
    )

    response = chat_model.invoke("What is the capital of France? ")
    print(response.content)


def demo_model_comparision():
    prompt = "Explain recursion in one sentence."

    models = {
        "gpt-4o-mini": init_chat_model(
            model="gpt-4o-mini",
            temperature=0.7,
            streaming=False
        ),
        "gpt-4o": init_chat_model(
            model="gpt-4o",
            temperature=0.7,
            streaming=False
        )
    }

    # if os.getenv("ANTHROPIC_API_KEY"):
    #     models["claude-sonnet-4-5-20250929"] = init_chat_model(
    #         model="claude-sonnet-4-5-20250929",
    #         model_provider="anthropic",
    #         temperature=0.7,
    #         streaming=False
    #     )

    print(f"Prompt: {prompt}\n")
    for model_name, model in models.items():
        response = model.invoke(prompt)
        print(f"Response from {model_name}: {response.content}\n")


def demo_message():
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(
            content="What's the weather liek today?")
    ]

    response = model.invoke(messages)
    print(response.content)

    # Multi-turn conversation using message objects
    messages.append(response)
    messages.append(HumanMessage(content="What about tomorrow?"))

    response = model.invoke(messages)
    print(f"Follow-up response form the assistant:{response.content}")


def exercise_multi_model():
    models = [
        ChatOpenAI(model="gpt-4o-mini", temperature=0.7),
        ChatOpenAI(model="gpt-4o", temperature=0.7)
    ]
    message = HumanMessage(content="What is AI?")

    resp_dict = {}

    for model in models:
        response = model.invoke([message])
        resp_dict[model.model_name] = response.content

    return resp_dict


if __name__ == "__main__":
    # demo_init_chat_model()
    # demo_model_comparision()
    # demo_message()
    # print(exercise_multi_model())
    pass
