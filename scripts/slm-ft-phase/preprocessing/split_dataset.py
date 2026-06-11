from datasets import Dataset
from pathlib import Path
import json

RANDOM_SEED = 42
TRAIN_RATIO = 0.80
VALID_RATIO = 0.10
TEST_RATIO = 0.10


def load_json_as_dataset(path: Path) -> Dataset:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(
            f"Expected a list of entries in {path}, got {type(data)}"
        )

    return Dataset.from_list(data)


def save_dataset(dataset: Dataset, path: Path) -> None:
    data = dataset.to_list()

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def split_dataset(dataset: Dataset):

    first_split = dataset.train_test_split(
        test_size=(1.0 - TRAIN_RATIO),
        seed=RANDOM_SEED
    )

    train_dataset = first_split["train"]
    temp_dataset = first_split["test"]

    second_split = temp_dataset.train_test_split(
        test_size=0.5,
        seed=RANDOM_SEED
    )

    validation_dataset = second_split["train"]
    test_dataset = second_split["test"]

    return train_dataset, validation_dataset, test_dataset


def process_one_dataset(dataset_path: Path) -> dict:
    """Process a deduplicated dataset, write splits, and return statistics.

    Returns a dictionary containing the original file name and the counts for
    train, validation, and test splits. The paths of the generated files are also
    included for completeness.
    """
    dataset = load_json_as_dataset(dataset_path)

    train_ds, val_ds, test_ds = split_dataset(dataset)

    stem = dataset_path.stem
    parent = dataset_path.parent

    train_path = parent / f"{stem}_train.json"
    val_path = parent / f"{stem}_validation.json"
    test_path = parent / f"{stem}_test.json"

    save_dataset(train_ds, train_path)
    save_dataset(val_ds, val_path)
    save_dataset(test_ds, test_path)

    # Print a human‑readable summary (unchanged from before)
    print(
        f"{dataset_path.name} → "
        f"{train_path.name} ({len(train_ds)}), "
        f"{val_path.name} ({len(val_ds)}), "
        f"{test_path.name} ({len(test_ds)})"
    )

    # Return a compact stats dict for the report
    return {
        "dataset": dataset_path.name,
        "train": len(train_ds),
        "validation": len(val_ds),
        "test": len(test_ds),
        "train_path": str(train_path),
        "validation_path": str(val_path),
        "test_path": str(test_path),
    }


def main() -> None:
    """Process each dataset and generate a consolidated split report."""
    dataset_paths = [
        Path("../../../datasets/fine-tuning/bam/bam_train_data_deduped.json"),
        Path("../../../datasets/fine-tuning/sam/sam_train_data_deduped.json"),
        Path("../../../datasets/fine-tuning/lom/lom_train_data_deduped.json"),
    ]

    report_entries = []
    for ds_path in dataset_paths:
        if not ds_path.is_file():
            raise FileNotFoundError(f"Dataset not found: {ds_path}")
        stats = process_one_dataset(ds_path)
        report_entries.append(stats)

    # Write a consolidated JSON report summarizing all splits
    report_path = Path(
        "../../../datasets/fine-tuning/reports") / "split_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report_entries, f, ensure_ascii=False, indent=2)
    print(f"Split report written to {report_path}")


if __name__ == "__main__":
    main()
