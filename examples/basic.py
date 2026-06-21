"""Minimal example: wrap an OpenAI client to route through Tenet."""
import os
import openai
import tenet

client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
client = tenet.wrap(client, tenet_key=os.environ["TENET_API_KEY"])

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Say hello in one word."}],
)
print(response.choices[0].message.content)
