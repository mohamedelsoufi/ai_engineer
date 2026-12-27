import os
import dotenv
from openai import OpenAI
import tiktoken
import time

dotenv.load_dotenv()


class ChatBot:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1"
        )
        self.messages = [
            {
                "role": "system",
                "content": """You are a helpful assistant. 
                your name is Mohamed.
                give short answers and be concise. 
                Introduce yourself in first message."""
            }
        ]
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def trim_messages(self, max_numbers=4):
        if len(self.messages) < max_numbers:
            return
        system_messages = [m for m in self.messages if m['role'] == "system"]
        other_messages = [m for m in self.messages if m['role'] != "system"]
        trimmed_messages = other_messages[-max_numbers:]

        self.messages = [*system_messages, *trimmed_messages]

    def bot(self, message):
        self.messages.append({"role": "user", "content": message})

        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=self.messages,
            stream=True,
        )

        # response_text = response.choices[0].message.content
        #
        # self.messages.append({"role": "assistant", "content": response_text})
        #
        # self.total_tokens += response.usage.total_tokens
        # self.input_tokens += response.usage.prompt_tokens
        # self.output_tokens += response.usage.completion_tokens

        response_text = ''
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end='', flush=True)
                    response_text += delta
                    time.sleep(0.05)

            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens

        print()

        self.messages.append({
            "role": "assistant",
            "content": response_text
        })

        self.trim_messages()
        return response_text

    def chat(self):
        encoding = tiktoken.get_encoding("cl100k_base")
        while True:
            user_input = input('Ask me something!: (type "q" to exit) ').strip().lower()

            if user_input == "q":
                print("Goodbye!")
                break
            token_count = len(encoding.encode(user_input))
            if token_count > 10:
                print(f"Your input exceeds the maximum token limit of 10 tokens. Your input has {token_count} tokens.")
                continue

            if self.total_tokens > 3000:
                print("Token limit exceeded. Please start a new session.")
                break
            self.bot(user_input)
            # print(bot_response)

    def reports(self):
        for message in self.messages:
            print(f"{message}")
        print(f"Consumed Tokens are: {self.total_tokens}")
        print(f"Input Tokens are: {self.input_tokens}")
        print(f"Output Tokens are: {self.output_tokens}")
        print(f"Cost: ${(self.input_tokens * 0.0001 + self.output_tokens * 0.0002) / 1_000_000}")


def main():
    bot = ChatBot()
    bot.chat()
    bot.reports()


if __name__ == "__main__":
    main()
