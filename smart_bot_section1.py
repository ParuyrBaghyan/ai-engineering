"""
    Section 1 Project: Smart Q&A Bot
    A production-ready question-answering bot with structured output
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing import List, Optional
from dotenv import load_dotenv
import os

load_dotenv()

# Configuration
if os.getenv("LANGSMITH_API_KEY"):
    os.environ["LANGSMITH_API_KEY"] = "true"
    os.environ.setdefault("LANGSMITH_PROJECT_NAME", "Smart Q&A Bot Project")
    print(f"LangSmith is configured.")

# Schema Definition


class QAResponse(BaseModel):
    answer: str = Field(description="The answer to the user's question")
    confidence: str = Field(
        description="Confidence level: high, medium, or low")
    reasoning: str = Field(
        description="The reasoning behind the answer provided")
    follow_up_questions: List[str] = Field(
        description="A list of follow-up questions related to the topic", default_factory=list)
    source_needed: bool = Field(
        description="Indicates wheather sources are needed for the answer", default=False)
