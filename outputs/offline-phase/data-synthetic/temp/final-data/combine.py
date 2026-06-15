import json

# Daftar file yang akan disatukan
file_paths = [
    "combined_valid_data.json",
    "valid_quality.json"
]

merged_data = []

# Membaca dan menggabungkan isi dari setiap file
for file_path in file_paths:
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            # Karena file berisi list of objects, kita gunakan extend
            if isinstance(data, list):
                merged_data.extend(data)
            else:
                print(
                    f"Peringatan: Format data di {file_path} bukan berupa list.")
        print(f"Berhasil memuat {len(data)} entri dari {file_path}")
    except FileNotFoundError:
        print(f"Error: File {file_path} tidak ditemukan.")
    except json.JSONDecodeError:
        print(f"Error: File {file_path} bukan format JSON yang valid.")

# Menyimpan hasil gabungan ke dalam file baru (Anda bisa mengubah nama file output di sini)
output_file = "combine_v2.json"

with open(output_file, 'w', encoding='utf-8') as out_f:
    json.dump(merged_data, out_f, indent=4, ensure_ascii=False)

print(f"\nPenggabungan selesai!")
print(f"Total data gabungan: {len(merged_data)} entri")
print(f"File disimpan di: {output_file}")
