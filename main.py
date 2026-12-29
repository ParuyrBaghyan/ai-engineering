from dotenv import load_dotenv

load_dotenv()

from langchain_core import __version__ as core_version
from langgraph.version import __version__ as lg_version
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

print(f"langchain-core version {core_version}")
print(f"langgraph version {lg_version}")


def main():
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
    response = llm.invoke("Say 'setup complete!' in one word")
    print(response)

    # llm_antropic = ChatAnthropic(model="claude-sonnet-4-5-20250929", temperature=0)
    # response_antropic = llm_antropic.invoke("Say 'setup complete!' in one word")
    # print(response_antropic)

if __name__ == "__main__":
    main()
