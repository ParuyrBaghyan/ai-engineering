from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

load_dotenv()

# prompt = ChatPromptTemplate.from_template("Tell me a {adjective} joke about {topic}.")

# message = prompt.format_messages(adjective="funny", topic="chickens")

# print(message)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant that translates {input_language} to {output_language}",
        ),
        ("human", "Translate the following text: {text}"),
    ]
)

messages = prompt.format_messages(
    input_language="English", output_language="French", text="I love programming."
)
model = init_chat_model(model="gpt-4o-mini", temperature=0)
response = model.invoke(messages)
print(response.content)


from langchain_core.messages import (
    AIMessage,
    ChatMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

messages = [
    HumanMessage(content="Hello"),
    AIMessage(content="Hi there! How can i assist you today?"),
    SystemMessage(content="This is a system message."),
    ToolMessage(content="Tool executed successfully."),
    ChatMessage(content="This is a general chat message."),
]

from langchain_core.prompts import FewShotChatMessagePromptTemplate

examples = [{"input": "happy", "output": "sad"}, {"input": "tall", "output": "short"}]

example_prompt = ChatPromptTemplate.from_messages(
    [("human", "{input}"), ("ai", "{output}")]
)

fewshot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt, examples=examples
)

final_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Give the opposite of each word."),
        fewshot_prompt,
        ("human", "{input}"),
    ]
)

model = init_chat_model(model="gpt-4o-mini", temperature=0)
response = model.invoke(final_prompt.format_messages(input="happy"))


system_prompt = ChatPromptTemplate.from_messages([("system", "You are a {role}.")])

user_prompt = ChatPromptTemplate.from_messages([("human", "{question}")])

full_prompt = system_prompt + user_prompt

fin = full_prompt.format_messages(role="helpful assistant", question="What is AI?")
