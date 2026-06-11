import json
import os
from collections import defaultdict


def split_data_by_status():
    # Path ke file JSON yang akan diproses
    input_file = r"d:\College\TASI-2526-113\after-semhas\outputs\offline-phase\data-synthetic\phase-4\phase_4_data_iter_2.json"
    output_dir = os.path.dirname(input_file)

    # Membaca data dari file JSON
    print(f"Membaca file dari: {input_file}")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 1. Definisikan dulu apa status yang ada dari seluruh data
    status_dict = defaultdict(list)
    unique_statuses = set()

    for item in data:
        # Mengambil status, jika tidak ada diberi nilai 'unknown'
        status = item.get("status", "unknown")
        unique_statuses.add(status)
        status_dict[status].append(item)

    print(
        f"\nStatus yang ditemukan dalam data ada {len(unique_statuses)} jenis:")
    for status in unique_statuses:
        print(f"- {status} ({len(status_dict[status])} data)")

    print("\nMemisahkan data ke dalam file yang berbeda...")
    # 2. Pisahkan jadi file yang berbeda
    for status, items in status_dict.items():
        # Buat nama file berdasarkan status, contoh: quality_fix_validated.json
        output_filename = f"phase_4_{status}_iter_2.json"
        output_path = os.path.join(output_dir, output_filename)

        with open(output_path, 'w', encoding='utf-8') as out_f:
            json.dump(items, out_f, indent=2, ensure_ascii=False)

        print(
            f"✅ Berhasil menyimpan {len(items)} data dengan status '{status}' ke {output_filename}")


if __name__ == "__main__":
    split_data_by_status()
