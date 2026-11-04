
import os
from types import SimpleNamespace

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

MODEL_NAME = "openai/gpt-oss-20b"


class GroqModel:
    """Groq wrapper with a LangChain-like invoke() interface."""

    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Check your .env file."
            )

        self.client = Groq(
            api_key=api_key,
            timeout=60.0,
            max_retries=2,
        )

    def invoke(self, prompt):
        # Normalize the input into a valid list of chat messages.
        if isinstance(prompt, str):
            messages = [
                {"role": "user", "content": prompt}
            ]

        elif isinstance(prompt, dict):
            content = prompt.get("content", prompt.get("prompt", str(prompt)))
            if not isinstance(content, str):
                content = str(content)

            messages = [
                {
                    "role": prompt.get("role", "user"),
                    "content": content,
                }
            ]

        elif isinstance(prompt, list):
            messages = []

            for message in prompt:
                if isinstance(message, dict):
                    role = message.get("role", "user")
                    content = message.get("content", "")

                elif hasattr(message, "content"):
                    # Supports LangChain HumanMessage/SystemMessage objects.
                    content = message.content
                    class_name = type(message).__name__.lower()

                    if "system" in class_name:
                        role = "system"
                    elif "ai" in class_name:
                        role = "assistant"
                    else:
                        role = "user"
                else:
                    role = "user"
                    content = str(message)

                # Groq's text-chat API expects string content here.
                if not isinstance(content, str):
                    content = str(content)

                messages.append({
                    "role": role,
                    "content": content,
                })

        elif hasattr(prompt, "content"):
            messages = [{
                "role": "user",
                "content": str(prompt.content),
            }]

        else:
            messages = [{
                "role": "user",
                "content": str(prompt),
            }]

        response = self.client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0,
            max_tokens=4096,
        )

        content = response.choices[0].message.content or ""

        return SimpleNamespace(content=content)


def get_model():
    return GroqModel()


if __name__ == "__main__":
    try:
        llm = get_model()
        response = llm.invoke("Reply with only: OK")
        print(response.content)

    except Exception as e:
        print(f"Error: {type(e).__name__}: {e}")
