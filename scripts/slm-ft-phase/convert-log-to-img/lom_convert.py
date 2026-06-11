import json
import matplotlib.pyplot as plt

# Tentukan path file log dan file output gambar
log_file_path = r"d:\College\TASI-2526-113\after-semhas\outputs\slm-ft-phase\training\lom\trainer_log.jsonl"
output_image_path = r"d:\College\TASI-2526-113\after-semhas\outputs\slm-ft-phase\training\lom\loss_curve.png"

train_steps = []
train_losses = []
eval_steps = []
eval_losses = []

with open(log_file_path, 'r') as f:
    for line in f:
        if not line.strip():
            continue

        data = json.loads(line)

        if "loss" in data and "current_steps" in data:
            train_steps.append(data["current_steps"])
            train_losses.append(data["loss"])

        if "eval_loss" in data and "current_steps" in data:
            eval_steps.append(data["current_steps"])
            eval_losses.append(data["eval_loss"])

plt.figure(figsize=(10, 6))

plt.plot(train_steps, train_losses,
         label='Training Loss', color='blue', alpha=0.6)

if eval_steps and eval_losses:
    plt.plot(eval_steps, eval_losses, label='Eval Loss',
             color='red', marker='o', linestyle='--')

plt.title('Training and Evaluation Loss')
plt.xlabel('Steps')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()

plt.savefig(output_image_path, dpi=300)
print(f"Grafik loss berhasil disimpan di: {output_image_path}")

plt.show()
