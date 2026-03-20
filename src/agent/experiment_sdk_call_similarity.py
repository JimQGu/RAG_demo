
from pydantic import BaseModel, Field
from langsmith import evaluate
from graph import rag_invoke
from google import genai
from google.genai import types

client = genai.Client() 

class Similarity_Score(BaseModel):
    similarity_score: int = Field(description="Semantic similarity score between 1 and 10, where 1 means unrelated and 10 means identical.")

# NOTE: This is our evaluator
def similarity_SDK(inputs: dict, reference_outputs: dict, outputs: dict):
    input_question = inputs["question"]
    reference_response = reference_outputs["output"]
    run_response = outputs["output"]
    
    completion = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=f"""You are a semantic similarity evaluator. Compare the meanings of two responses to a question, Reference Response and New Response, where the reference is the correct answer, and we are trying to judge if the new response is similar. Provide a score between 1 and 10, where 1 means completely unrelated, and 10 means identical in meaning.

Question: {input_question}
Reference Response: {reference_response}
Run Response: {run_response}""",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Similarity_Score,
        )
    )

    similarity_score = Similarity_Score.model_validate_json(completion.text)
    return {"score": similarity_score.similarity_score, "key": "similarity"}



dataset_name = "GroundTrue_SDK"


def target_function(inputs: dict):
    return rag_invoke(inputs["question"])

evaluate(
    target_function,
    data=dataset_name,
    evaluators=[similarity_SDK],
    experiment_prefix="sdk_similarity_t1"
)

print("SDK Experiment completed!")