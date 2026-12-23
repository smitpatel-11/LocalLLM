from local_llm import generate


def analyze_task(task):

    response = generate(
        prompt=f"Analyze this task: {task}",

        system_prompt="""
        You are an AI agent.
        Be concise and return actionable steps.
        """
    )

    return response


def summarize(text):

    return generate(
        prompt=f"Summarize this text: {text}",
        max_tokens=256
    )


def main():

    result = analyze_task(
        "Build an AI agent that organizes files."
    )

    print(result)


if __name__ == "__main__":
    main()