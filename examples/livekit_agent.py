"""LiveKit agent with Tenet observability."""
import os
from livekit.agents import AgentSession, Agent, RoomInputOptions
from livekit.plugins import openai
from tenet.livekit import TenetLLM

llm = TenetLLM(
    tenet_key=os.environ["TENET_API_KEY"],
    llm=openai.LLM(model="gpt-4o", api_key=os.environ["OPENAI_API_KEY"]),
)

session = AgentSession(llm=llm)
