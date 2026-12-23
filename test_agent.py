from local_llm import generate

SYSTEM_PROMPT = """
    You are an AI agent.
    Be concise and return actionable steps. And to the point answer only.
"""

TEST_QUESTION = """
    What is harness Engineering?
"""


def test_ask(question):

    response = generate(
        prompt=question,
        system_prompt=SYSTEM_PROMPT
    )

    return response


def main():

    result = test_ask(TEST_QUESTION)

    print(result)


if __name__ == "__main__":
    main()