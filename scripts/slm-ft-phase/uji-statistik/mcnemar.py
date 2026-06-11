import json
import numpy as np
from statsmodels.stats.contingency_tables import mcnemar

def load_em_results(file_path):
    """Memuat atribut 'em' dari file JSON."""
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    # Navigasi ke dalam 'details' jika struktur JSON seperti yang Anda tunjukkan
    if isinstance(data, dict) and 'details' in data:
        data = data['details']
    elif isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, list):
                data = value
                break
    
    if not isinstance(data, list):
        raise ValueError(f"Format JSON di {file_path} tidak dikenali.")

    # Mengembalikan list of dict agar kita bisa akses 'id', 'pred', dan 'em'
    return data

def run_mcnemar_debug(base_data, ft_data):
    # Pastikan jumlah data sama
    min_len = min(len(base_data), len(ft_data))
    
    a = b = c = d = 0
    adaptasi_samples = []
    degradasi_samples = []

    for i in range(min_len):
        b_item = base_data[i]
        f_item = ft_data[i]
        
        b_em = int(float(b_item.get('em', 0)))
        f_em = int(float(f_item.get('em', 0)))
        
        if b_em == 1 and f_em == 1:
            a += 1
        elif b_em == 1 and f_em == 0:
            b += 1
            degradasi_samples.append((b_item, f_item))
        elif b_em == 0 and f_em == 1:
            c += 1
            adaptasi_samples.append((b_item, f_item))
        elif b_em == 0 and f_em == 0:
            d += 1
            
    table = [[a, b], [c, d]]
    result = mcnemar(table, exact=False, correction=True)
    
    return table, result, adaptasi_samples, degradasi_samples

# 1. Tentukan path file Anda
file_before_ft = '../../../outputs/slm-ft-phase/sam-evaluation/sam_baseline_evaluation.json'
file_after_ft = '../../../outputs/slm-ft-phase/sam-evaluation/sam_model_evaluation.json'

try:
    data_base = load_em_results(file_before_ft)
    data_ft = load_em_results(file_after_ft)

    table, res, adapt_list, deg_list = run_mcnemar_debug(data_base, data_ft)

    print("=== KONTROL KUALITAS (DEBUG) ===")
    
    # 1. Tampilkan contoh adaptasi (0 -> 1)
    if adapt_list:
        print(f"\n[SAMPLE ADAPTASI] Menemukan {len(adapt_list)} perubahan dari SALAH ke BENAR.")
        sample_b, sample_f = adapt_list[0] # Ambil contoh pertama
        print(f"ID Data: {sample_b.get('id')}")
        print(f"Prediksi SEBELUM FT: {sample_b.get('pred')}")
        print(f"Prediksi SESUDAH FT: {sample_f.get('pred')}")
        print(f"Ground Truth (Gold): {sample_f.get('gold')}")
    
    # 2. Tampilkan contoh degradasi (1 -> 0) jika ada
    if deg_list:
        print(f"\n[SAMPLE DEGRADASI] Menemukan {len(deg_list)} perubahan dari BENAR ke SALAH.")
    else:
        print("\n[INFO] Tidak ditemukan degradasi (0 kasus). Model tetap konsisten.")

    print("\n" + "="*30)
    print("=== STATISTIK FINAL ===")
    print(f"Matriks Kontingensi:\n{np.array(table)}")
    print(f"P-Value: {res.pvalue:.15f}")
    
    if res.pvalue < 0.01:
        print("KESIMPULAN: SIGNIFIKAN. Fine-tuning memberikan perubahan nyata.")

except Exception as e:
    print(f"Terjadi Error: {e}")