import json
import pathlib
from typing import List, Dict, Tuple


def load_json(file_path: pathlib.Path) -> List[Dict]:
    with file_path.open('r', encoding='utf-8') as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(
            f"Expected a list of entries in {file_path}, got {type(data)}")
    return data


def deduplicate_entries(entries: List[Dict]) -> List[Dict]:
    seen: set[Tuple[str, str]] = set()
    unique: List[Dict] = []
    for entry in entries:
        instruction = entry.get('instruction')
        output = entry.get('output')
        if instruction is None or output is None:
            unique.append(entry)
            continue
        key = (instruction, output)
        if key not in seen:
            seen.add(key)
            unique.append(entry)
    return unique


def main() -> None:
    dataset_paths = [
        "../../../datasets/fine-tuning/bam/bam_train_data.json",
        "../../../datasets/fine-tuning/sam/sam_train_data.json",
        "../../../datasets/fine-tuning/lom/lom_train_data.json",
    ]

    report_lines = [
        "Laporan Deduplikasi Dataset",
        "===========================",
        ""
    ]

    for dataset_path_str in dataset_paths:
        dataset_path = pathlib.Path(dataset_path_str)
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")
        entries = load_json(dataset_path)
        deduped_entries = deduplicate_entries(entries)

        output_path = dataset_path.parent / f"{dataset_path.stem}_deduped.json"
        with output_path.open('w', encoding='utf-8') as f:
            json.dump(deduped_entries, f, ensure_ascii=False, indent=4)

        model_name = dataset_path.stem.split('_')[0].upper()
        report_lines.append(f"Dataset {model_name}:")
        report_lines.append(
            f"- Jumlah data awal (sebelum deduplikasi): {len(entries)}")
        report_lines.append(
            f"- Jumlah data akhir (setelah deduplikasi): {len(deduped_entries)}")
        report_lines.append(
            f"- Duplikat dihapus: {len(entries) - len(deduped_entries)}")
        report_lines.append("")

        print(
            f"{dataset_path.name}: removed {len(entries) - len(deduped_entries)} duplicate entries; "
            f"output written to {output_path} ({len(deduped_entries)} unique entries)."
        )

    report_path = pathlib.Path("report.txt")
    with report_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print(f"Report telah dibuat: {report_path.resolve()}")


if __name__ == "__main__":
    main()
