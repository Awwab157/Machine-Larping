"""Replace the last markdown cell (the 'Findings/Conclusions' placeholder) of a notebook with text from a file.
Usage: python set_findings.py <notebook> <markdown file>"""
import sys
import nbformat

nb = nbformat.read(sys.argv[1], as_version=4)
text = open(sys.argv[2], encoding="utf-8").read()
i = max(k for k, c in enumerate(nb.cells) if c.cell_type == "markdown")
nb.cells[i].source = text
nbformat.write(nb, sys.argv[1])
print("updated cell", i)
