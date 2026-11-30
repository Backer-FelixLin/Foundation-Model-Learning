
import json
from pathlib import Path

source = Path("./Unit7_Classification_Fundamentals&MLP_Project/2_多层感知机.ipynb")
target = Path("./Unit7_Classification_Fundamentals&MLP_Project/MLP_demo.ipynb")

# Read original notebook
nb = json.loads(source.read_text(encoding="utf-8"))

# Keep only code cells
nb["cells"] = [
    {**cell, "outputs": [], "execution_count": None}
    for cell in nb["cells"]
    if cell["cell_type"] == "code"
]

# Save as a new notebook
if target.exists():
    raise FileExistsError(f"Target already exists: {target}")

target.write_text(
    json.dumps(nb, ensure_ascii=False, indent=1),
    encoding="utf-8"
)

print(f"Copied {len(nb['cells'])} code cells to {target}")



