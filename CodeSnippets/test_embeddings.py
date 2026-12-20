from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()  #by default looks for .env file

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

response = client.embeddings.create(
    model=os.getenv("EMBED_MODEL"),
    input=["I am a good coder","I am a good programmer"]
)

for i,emb in enumerate(response.data):
    print(f"Embedding Length for input {i}: {len(emb.embedding)}")  # Print first 10 dimensions of the embedding
