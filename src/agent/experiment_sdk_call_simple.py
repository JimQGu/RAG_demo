
from langsmith import evaluate
from graph import rag_invoke

dataset_name = "GroundTrue_SDK"

def is_concise_SDK(reference_outputs: dict, outputs: dict) -> dict:
    print(f"{outputs}")
    score = len(outputs["output"]) < 1.5 * len(reference_outputs["output"])
    return {"key": "is_concise_SDK", "score": int(score)}

def target_function(inputs: dict):
    return rag_invoke(inputs["question"])

evaluate(
    target_function,
    data=dataset_name,
    evaluators=[is_concise_SDK],
    experiment_prefix="sdk_call_t3"
)

print("SDK Experiment completed!")