import ollama
import numpy as np


def get_embedding(text):

    response = ollama.embeddings(
        model="nomic-embed-text",
        prompt=text
    )

    return np.array(response["embedding"])


def cosine_similarity(vector_a, vector_b):

    dot_product = np.dot(vector_a, vector_b)

    magnitude_a = np.linalg.norm(vector_a)

    magnitude_b = np.linalg.norm(vector_b)

    return dot_product / (magnitude_a * magnitude_b)


with open("memories.txt", "r") as file:

    memories = [line.strip() for line in file if line.strip()]


memory_embeddings = []

for memory in memories:

    embedding = get_embedding(memory)

    memory_embeddings.append(embedding)


query = input("Ask a question: ")

query_embedding = get_embedding(query)

scores = []

for index, memory_embedding in enumerate(memory_embeddings):

    score = cosine_similarity(query_embedding, memory_embedding)

    scores.append((score, memories[index]))


scores.sort(reverse=True)

top_memories = []

print("\nRetrieved Context:\n")

for score, memory in scores[:3]:

    top_memories.append(memory)

    print("Score:", round(score, 4))
    print("Memory:", memory)
    print("-" * 50)


context = "\n".join(top_memories)

prompt = f"""
Use the following retrieved context to answer the question.

Context:
{context}

Question:
{query}

Answer clearly and accurately.
"""


response = ollama.chat(
    model="qwen2.5-coder:1.5b",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

answer = response["message"]["content"]

print("\nAI Answer:\n")

print(answer)
