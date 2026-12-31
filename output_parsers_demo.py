from langchain_core.prompts import (
    FewShotChatMessagePromptTemplate,
    MessagesPlaceholder,
    ChatPromptTemplate
)
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser, PydanticOutputParser
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field

load_dotenv()
llm = init_chat_model(model="gpt-4o-mini", temperature=0)

# StrOutputParser
# prompt = ChatPromptTemplate.from_messages("Write a short poem about {topic}")


# parser = StrOutputParser()

# chain = prompt | llm | parser

# result = chain.invoke({"topic": "nature"})


# JsonOutputParser

# prompt = ChatPromptTemplate.from_template(
#     "Return JSON object with 'name' and 'age' for: {description}")

# parser = JsonOutputParser()

# chain = prompt | llm | parser

# result = chain.invoke({"description": "A 25-year-old developer named Alex"})


# PydanticOutputParser

# class Person(BaseModel):
#     name: str = Field(description="The person's name")
#     age: int = Field(description="The person's age")
#     occupation: str = Field(description="The person's occupation")


# parser = PydanticOutputParser(pydantic_object=Person)

# prompt = ChatPromptTemplate.from_template(
#     "Return a JSON object with 'name' , 'age' and 'occupation' for {description}").partial(format_instruction=parser.get_format_instructions())
# chain = prompt | llm | parser
# result = chain.invoke({"description": "A 30-year-old artist named Maria"})
# print(result)

# Structured Output
class MovieReview(BaseModel):
    title: str = Field(description="Title")
    review: str = Field(description="Review")
    rating: int = Field(description="Rating")


structured_model = llm.with_structured_output(MovieReview)

result = structured_model.invoke(
    "Review: Inception is a mind-bending thriller. 9/10")

print(result)
