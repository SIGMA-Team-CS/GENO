from geno.config import load_config
from geno.agent.langchain_agent import build_chat_model


def main():
    config = load_config()

    llm = build_chat_model(config.llm)

    print("Testing LLM connection...")

    response = llm.invoke(
        "Reply with exactly: LLM WORKING"
    )

    print("\nLLM Response:")
    print(response.content)


if __name__ == "__main__":
    main()