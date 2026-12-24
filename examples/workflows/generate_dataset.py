"""Generate a 300-image dataset through the reusable workflow layer."""
from syngen_workflows import generate_dataset


if __name__ == "__main__":
    result = generate_dataset(
        "configs/pipeline.yaml",
        num_images=300,
        backend="cycles",
        output_dir="outputs/workflow-example",
    )
    print("Output:", result.output_dir)
    print("Summary:", result.summary)
