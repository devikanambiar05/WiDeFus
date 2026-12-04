from pathlib import Path

folders = [
    "sim",
    "decomp",
    "experiments",
    "notebooks"
]

for folder in folders:
    Path(folder).mkdir(
        parents=True,
        exist_ok=True
    )

# Create package initialization files
for folder in ["sim", "decomp"]:
    Path(folder, "__init__.py").touch()

print("WiDeFus structure created!")