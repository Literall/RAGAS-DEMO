import asyncio
from datetime import datetime

from ragas import experiment, evaluate
from ragas.dataset import Dataset  # or: from ragas import Dataset, depending on version
from ragas.metrics import faithfulness
from ragas.dataset_schema import SingleTurnSample, EvaluationDataset

# 1. Your system function (sync example)
def my_system_function(user_input: str, model: str = "gpt-4o", temperature: float = 0.1):
    # TODO: call OpenAI / your pipeline here.
    # For now, just echo.
    return f"[{model}, temp={temperature}] Response to: {user_input}"


# 2. Baseline experiment
import asyncio
from datetime import datetime

from ragas import experiment, evaluate
from ragas.metrics import faithfulness
from ragas.dataset_schema import SingleTurnSample, EvaluationDataset

def ensure_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]  # wrap non-list into a list


def my_system_function(user_input: str, model: str = "gpt-4o", temperature: float = 0.1):
    # TODO: real OpenAI / pipeline call here
    return f"[{model}, temp={temperature}] Response to: {user_input}"


@experiment()
async def my_experiment(row: dict):
    # Clean row (drop None keys just like you had)
    clean_row = {k: v for k, v in row.items() if k is not None}

    # 1) Call your system under test
    response = await asyncio.to_thread(
        my_system_function,
        clean_row["input"],
    )

    print("contexts: ", clean_row["retrieved_contexts"])

    # 2) Build a SingleTurnSample for THIS row
    sample = SingleTurnSample(
        user_input=clean_row["input"],
        response=response,                      # <- model’s answer
        reference=clean_row["ground_truth"],    # <- your labeled answer
        retrieved_contexts=ensure_list(clean_row["retrieved_contexts"]),
    )

    eval_ds = EvaluationDataset(samples=[sample])

    # 3) Run ragas faithfulness just for this row
    result = evaluate(dataset=eval_ds, metrics=[faithfulness])

    # Depending on ragas version, result is usually a dict like:
    # {'faithfulness': 0.87}
    faith_score = result["faithfulness"]

    # 4) Return all experiment metadata + faithfulness
    return {
        **clean_row,
        "response": response,
        "experiment_name": "baseline_v1",
        "model_version": "gpt-4o",
        "timestamp": datetime.now().isoformat(),
        "faithfulness": faith_score,
    }



# 3. Model comparison experiment
@experiment()
async def model_comparison_experiment(row: dict, model_name: str, temperature: float):
    # If my_system_function can accept model_name + temp, pass them through
    clean_row = {k: v for k, v in row.items() if k is not None}

    response = await asyncio.to_thread(
        my_system_function,
        row["input"],
        model_name,
        temperature,
    )

    return {
        **clean_row,
        "response": response,
        "experiment_name": f"{model_name}_temp_{temperature}",
        "model_name": model_name,
        "temperature": temperature,
    }


async def main():
    # 4. Load dataset from local CSV
    # Depending on your version, this might instead be Dataset.from_csv("...")
    dataset = Dataset.load(
        name="test_1_dataset",
        backend="local/csv",
        root_dir="./",
    )

    # 5. Run baseline experiment
    baseline_results = await my_experiment.arun(dataset)
    print("Baseline experiment done:", baseline_results)

    # # 6. Run model comparison with different params
    # results_gpt4 = await model_comparison_experiment.arun(
    #     dataset, model_name="gpt-4o", temperature=0.1
    # )
    # print("GPT-4o results:", results_gpt4)

    # results_gpt35 = await model_comparison_experiment.arun(
    #     dataset, model_name="gpt-3.5-turbo", temperature=0.1
    # )
    # print("GPT-3.5 results:", results_gpt35)


if __name__ == "__main__":
    asyncio.run(main())
