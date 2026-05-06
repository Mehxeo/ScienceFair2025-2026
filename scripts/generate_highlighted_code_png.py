import os
from pathlib import Path

file_path = Path(__file__).resolve().parents[1] / 'pendulum_energy_harvesting.py'
output_png = Path(__file__).resolve().parents[1] / 'highlighted_code.png'

with open(file_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

text = ''.join(lines)

# Helper: extract top-level function by name
def extract_function(name):
    start_idx = None
    for i, line in enumerate(lines):
        if line.startswith(f"def {name}("):
            start_idx = i
            break
    if start_idx is None:
        return None
    # Capture until next top-level def or class
    block = []
    for line in lines[start_idx:]:
        if line.startswith('def ') and len(block)>0:
            break
        if line.startswith('class ') and len(block)>0:
            break
        block.append(line)
    return ''.join(block)

# Helper: extract method 'equations' inside a class
def extract_class_method(class_name, method_name='equations'):
    start_idx = None
    class_indent = None
    for i, line in enumerate(lines):
        if line.lstrip().startswith(f'class {class_name}'):
            class_indent = len(line) - len(line.lstrip())
            start_idx = i
            break
    if start_idx is None:
        return None
    # find method
    method_start = None
    for j, line in enumerate(lines[start_idx+1:], start_idx+1):
        stripped = line.lstrip()
        if stripped.startswith(f'def {method_name}(') and (len(line)-len(stripped))>class_indent:
            method_start = j
            method_indent = len(line) - len(stripped)
            break
    if method_start is None:
        # sometimes method is defined with 'def equations(self, t, y):' but indented further
        for j, line in enumerate(lines[start_idx+1:], start_idx+1):
            if 'def equations(' in line and (len(line)-len(line.lstrip()))>class_indent:
                method_start = j
                method_indent = len(line) - len(line.lstrip())
                break
    if method_start is None:
        return None
    block = []
    for line in lines[method_start:]:
        indent = len(line) - len(line.lstrip())
        # include lines that are at least indented to method_indent or blank lines
        if line.strip()=='' or indent>=method_indent:
            block.append(line)
        else:
            break
    return ''.join(block)

blocks = []
# Wave input function
wave = extract_function('ocean_input')
if wave:
    blocks.append(('Wave input generation', wave))
# Single pendulum equations
single_eq = extract_class_method('SinglePendulumSystem')
if single_eq:
    blocks.append(('Single pendulum EOM', single_eq))
# Double pendulum equations
double_eq = extract_class_method('DoublePendulumSystem')
if double_eq:
    blocks.append(('Double pendulum EOM', double_eq))
# Energy calculation
energy = extract_function('calculate_energy_harvested')
if energy:
    blocks.append(('Energy calculation', energy))

# Render to PNG using matplotlib
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

font = FontProperties(family='DejaVu Sans Mono', size=10)

# build combined text with labels
combined_lines = []
for title, block in blocks:
    combined_lines.append('# ' + title + '\n')
    combined_lines.extend(block.splitlines(True))
    combined_lines.append('\n')

# Estimate figure size
lines_count = len(combined_lines)
fig_w = 12
fig_h = max(2, lines_count * 0.18)

fig = plt.figure(figsize=(fig_w, fig_h), dpi=150)
plt.axis('off')
plt.text(0, 1, ''.join(combined_lines), fontproperties=font, va='top', family='monospace')
plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
fig.savefig(output_png, bbox_inches='tight')
print(f'Wrote {output_png}')
