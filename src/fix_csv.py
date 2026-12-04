import csv
from pathlib import Path

csv_path = Path("data/train.csv")
lines = csv_path.read_text(encoding="utf-8").splitlines()

header = lines[0]
fixed_rows = []

for line_num, line in enumerate(lines[1:], start=2):
    if not line.strip():
        continue
    if "," not in line:
        print(f"Revisar línea {line_num} sin coma: {line}")
        continue
    # Divide solo en la última coma (asumiendo que la intención viene al final y no tiene comas)
    text_part, intent_part = line.rsplit(",", 1)
    # Quita comillas exteriores si ya traía algunas, para no duplicarlas
    text_clean = text_part.strip()
    if len(text_clean) >= 2 and text_clean.startswith('"') and text_clean.endswith('"'):
        text_clean = text_clean[1:-1].replace('""', '"')
    fixed_rows.append((text_clean, intent_part.strip()))

with csv_path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["text", "intent"])
    writer.writerows(fixed_rows)

print(f"Listo: {len(fixed_rows)} filas guardadas en {csv_path}")