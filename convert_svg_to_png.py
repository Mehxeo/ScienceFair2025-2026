from pathlib import Path
import sys

SVG = Path(__file__).parent / "science_fair_flow_diagram.svg"
PNG = Path(__file__).parent / "science_fair_flow_diagram.png"

try:
    import cairosvg
except Exception as e:
    print("CAIROSVG_MISSING", e)
    sys.exit(2)

print(f"Converting {SVG} -> {PNG} ...")
# output_width can be adjusted for higher DPI; leaving None preserves SVG size scaling
cairosvg.svg2png(url=str(SVG), write_to=str(PNG), output_width=3000)
print(f"Saved PNG: {PNG}")
