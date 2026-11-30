"""Execute a notebook in place with nbclient (cwd = notebook's folder) and print text outputs."""
import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient

path = Path(sys.argv[1]).resolve()
nb = nbformat.read(path, as_version=4)
client = NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}})
try:
    client.execute()
finally:
    nbformat.write(nb, path)
    for i, c in enumerate(nb.cells):
        if c.cell_type != "code":
            continue
        for o in c.get("outputs", []):
            if o.output_type == "stream":
                print(f"--- cell {i} ---\n{o.text}")
            elif o.output_type in ("execute_result", "display_data") and "text/plain" in o.get("data", {}):
                if "image/png" not in o["data"]:
                    print(f"--- cell {i} ---\n{o['data']['text/plain']}")
            elif o.output_type == "error":
                print(f"--- cell {i} ERROR ---\n{o.ename}: {o.evalue}")
