from PIL import Image, ImageDraw, ImageFont
from math import sin, pi
from pathlib import Path

OUT = Path(__file__).parent / "science_fair_flow_diagram.png"
W, H = 3600, 1260
bg = (247, 251, 255)
box_fill = (255,255,255)
box_stroke = (43,108,176)
label_color = (11,37,54)
sub_color = (18,51,51)
arrow_color = box_stroke

img = Image.new('RGB',(W,H),bg)
d = ImageDraw.Draw(img)

# Try to load Arial; fall back
try:
    font_label = ImageFont.truetype(r"C:/Windows/Fonts/arialbd.ttf", 72)
    font_sub = ImageFont.truetype(r"C:/Windows/Fonts/arial.ttf", 40)
except Exception:
    font_label = ImageFont.load_default()
    font_sub = ImageFont.load_default()

# positions scaled from SVG layout
margin_x = 180
margin_y = 180
box_w = 960
box_h = 660

# Draw boxes
boxes = [(margin_x, margin_y), (margin_x+740, margin_y), (margin_x+1480, margin_y)]
for x,y in boxes:
    # rounded rect
    d.rounded_rectangle([x,y,x+box_w,y+box_h], radius=48, fill=box_fill, outline=box_stroke, width=24)

# Wave input label
d.text((boxes[0][0]+60, boxes[0][1]+60), "Wave Input", fill=label_color, font=font_label)
d.text((boxes[0][0]+60, boxes[0][1]+120), "External forcing: f(t)", fill=sub_color, font=font_sub)
# draw sine wave
sx = boxes[0][0]+60
sy = boxes[0][1]+300
wave_w = box_w - 180
points = []
for i in range(wave_w):
    x = sx + i
    y = sy + int(80 * sin((i/wave_w) * 4 * pi))
    points.append((x,y))
d.line(points, fill=label_color, width=14)

# Pendulum label
d.text((boxes[1][0]+60, boxes[1][1]+60), "Pendulum Motion", fill=label_color, font=font_label)
d.text((boxes[1][0]+60, boxes[1][1]+120), "Modeled dynamics & damping", fill=sub_color, font=font_sub)
# pendulum icon
px = boxes[1][0]+box_w//2
py = boxes[1][1]+box_h//2
d.line([(px, py-220),(px,py-40)], fill=label_color, width=14)
d.ellipse([(px-120, py+40),(px+120, py+200)], fill=(240,248,255), outline=label_color, width=10)
# small dashed
for t in range(0,80,10):
    d.line([(px,py-220),(px-200+ t*2, py-40+t)], fill=(154,174,203), width=6)

# Energy output
d.text((boxes[2][0]+60, boxes[2][1]+60), "Energy Output", fill=label_color, font=font_label)
d.text((boxes[2][0]+60, boxes[2][1]+120), "Electrical: via generator loading", fill=sub_color, font=font_sub)
# bolt icon
bx = boxes[2][0]+box_w-220
by = boxes[2][1]+box_h//2 - 40
bolt = [(bx-30, by-100),(bx+10, by-30),(bx-20, by-30),(bx+30, by+100),(bx-10, by+20),(bx+40, by+20)]
d.polygon(bolt, fill=(179,91,0), outline=(138,63,0))

# arrows
d.line([(boxes[0][0]+box_w+20, boxes[0][1]+box_h//2),(boxes[1][0]-20, boxes[1][1]+box_h//2)], fill=arrow_color, width=36)
d.line([(boxes[1][0]+box_w+20, boxes[1][1]+box_h//2),(boxes[2][0]-20, boxes[2][1]+box_h//2)], fill=arrow_color, width=36)

# central caption and equation
caption_font = font_label
subfont = font_sub
cap_text = "Mechanical → Electrical Energy Conversion"
d.text((W//2, boxes[0][1]+box_h+80), cap_text, fill=label_color, font=caption_font, anchor='mm')
equation = "Equation: m x'' + c x' + k x = f(t)  (damping c models generator load)"
d.text((W//2, boxes[0][1]+box_h+180), equation, fill=sub_color, font=subfont, anchor='mm')

img.save(OUT)
print('Saved', OUT)
