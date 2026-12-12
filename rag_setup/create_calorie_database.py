
from openai import OpenAI
from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

llm = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def setup_food_agent():
    """
    Initialize Food Agent using calorie text database.
    """

    # Load nutrition database
    project_dir = Path(__file__).resolve().parent.parent
    file_path = project_dir / "data" / "calorie_database.txt"

    with open(file_path, "r", encoding="utf-8") as f:
        documents = f.read().split("\n\n---\n\n")

    def food_agent(query: str):
        """
        Retrieve food information and generate an answer.
        """

        # Retrieve relevant documents
        keywords = [
            word.lower()
            for word in query.split()
            if len(word) > 2
        ]

        relevant_docs = [
            doc for doc in documents
            if any(word in doc.lower() for word in keywords)
        ][:3]

        if not relevant_docs:
            return "No relevant food information found."

        context = "\n\n".join(relevant_docs)

        # Generate nutrition response
        response = llm.chat.completions.create(
            model=os.getenv("OPENAI_MODEL"),
            messages=[
                {
                    "role": "system",
                    "content": """
                    You are a Food Nutrition Agent.
                    Answer using the provided nutrition database.
                    Explain calories and energy per 100 grams.
                    Do not invent nutritional values.
                    If information is unavailable, say so.
                    """
                },
                {
                    "role": "user",
                    "content": f"""
                    Question: {query}

                    Nutrition Data:
                    {context}

                    Provide a clear and helpful answer.
                    """
                }
            ]
        )

        return response.choices[0].message.content

    return food_agent


# Initialize Food Agent
agent = setup_food_agent()

# Test Food Agent
print(agent("Tell me about banana nutrition"))
