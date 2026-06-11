import pandas as pd

# Membaca file CSV
df = pd.read_csv('results_top_k.csv')

# Menghitung total untuk setiap jenis error_type
total_error_type = df['error_type'].value_counts()

# Menampilkan hasil
print("Total masing-masing Error Type:")
print(total_error_type)