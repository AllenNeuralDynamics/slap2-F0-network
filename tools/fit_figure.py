"""Figure of the network that estimates what is left after the field's shared changes are fitted (``ModelConfig.field_fit``,
``slap2_f0/fieldfit.py``; docs/plan.md, "The field's shared changes are fitted first").

usage: python fit_figure.py [OUT.svg]   (default docs/figures/field_fit.svg)

The numbers are those of the checkpoint's configuration, written in by hand. A PNG for viewing:
    chrome --headless=new --hide-scrollbars --force-device-scale-factor=2 --window-size=1500,880 \\
        --screenshot=OUT.png file:///.../OUT.svg
"""
import sys
from pathlib import Path
from xml.sax.saxutils import escape

OUT = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / "docs" / "figures" / "field_fit.svg")
W, H = 1500, 880
C = {"blue": ("#DCE8F7", "#2F5F9E"), "purple": ("#ECE4F6", "#6B44A0"), "gray": ("#F2F3F5", "#5D6B7A"), "slate": ("#E8ECF1", "#34495E"),
     "olive": ("#F4F0CF", "#7A6400"), "pink": ("#FADFEA", "#A8326E"), "orange": ("#FBE6CF", "#B5651D"), "ink": "#1F2933", "muted": "#52606D"}
out = []


def text(x, y, s, size=12.5, weight="normal", fill=None, anchor="start"):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill or C["ink"]}" text-anchor="{anchor}">{escape(s)}</text>')


def rect(x, y, w, h, fill, stroke, sw=1.3, rx=7, dash=""):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"'
               + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")


def path(points, arrow=True, color=None, sw=1.8):
    d = "M" + " L".join(f"{x},{y}" for x, y in points)
    out.append(f'<path d="{d}" fill="none" stroke="{color or C["muted"]}" stroke-width="{sw}"' + (' marker-end="url(#arr)"' if arrow else "") + "/>")


def box(x, y, w, h, color, title, lines, right="", dash=""):
    f, s = C[color]
    rect(x, y, w, h, f, s, dash=dash)
    text(x + 12, y + 21, title, 13.5, "bold", s)
    if right:
        text(x + w - 12, y + 21, right, 12, "bold", s, "end")
    for i, ln in enumerate(lines):
        text(x + 12, y + 41 + i * 17, ln)


out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">')
out.append('<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
           f'<path d="M0,0 L10,5 L0,10 z" fill="{C["muted"]}"/></marker></defs><rect width="{W}" height="{H}" fill="#FFFFFF"/>')
text(20, 34, "F0 network with the field fitted first (“fit”, iGluSnFR4f, 80 Hz)", 21, "bold")
text(20, 57, "What the whole field does together is fitted, with nothing learned. The network sees the movie without it and estimates only what a pixel does by itself.",
     13, fill=C["muted"])
for x, s in ((20, "1  Inputs"), (370, "2  Fit of the field, then the network"), (1100, "3  F0 and its parts")):
    text(x, 90, s, 15.5, "bold")

# inputs
box(20, 104, 310, 92, "gray", "Movie", ["the whole field, every frame;", "for the network a window of 732 frames", "(9 s) and 102 × 102 px at a time"])
box(20, 212, 310, 109, "pink", "Depth image", ["how much each pixel changes per µm of depth:", "from the reference stack, refined with the", "recording’s other trials;",
                                                "beside it the mean image’s gradients"])
box(20, 337, 310, 109, "orange", "Image of synchronous activity", ["how far each pixel follows the synapses that", "are active together, learned from the other",
                                                                  "trials (at least 5 trials; without it the fit", "does without)"])
box(20, 560, 310, 126, "olive", "Statistics maps", ["one value per pixel: variance beyond photon", "noise, skewness, event size and activity share,",
                                                    "sample counts (this trial); slow variance and", "shared components (the other trials);", "21 channels"])
box(20, 702, 310, 58, "gray", "Sub-pixel position of every frame", ["how much interpolation blurs it"])

# the fit
fx, fw = 370, 690
rect(fx, 104, fw, 342, "#FFFFFF", C["pink"][1], 1.6)
text(fx + 14, 127, "Fit of the field’s quiet pixels, frame by frame", 14.5, "bold", C["pink"][1])
text(fx + fw - 14, 127, "no learned parameters", 12.5, "bold", C["pink"][1], "end")
box(fx + 14, 142, 322, 126, "pink", "Motion", ["depth, shift (2), focus, stretch and shear (4);", "every frame.", "Each course counts as far as two halves of",
                                                "the field agree on it, its slow and its fast", "part separately"])
box(fx + 354, 142, 322, 126, "pink", "Slow brightness", ["blood, laser power, bleaching: of the field and", "around each pixel (12 px); slower than 3 s.",
                                                          "The level that the brightness rises from, not", "its average: activity only adds light to it"])
box(fx + 14, 282, 322, 76, "orange", "Synchronous activity", ["what goes with its image; taken out of the", "slow brightness"], dash="5 4")
box(fx + 354, 282, 322, 76, "orange", "Fast shared brightness", ["what the field does within less than 3 s:", "mostly the glutamate of many synapses"], dash="5 4")
text(fx + 14, 382, "Dashed: given beside F0, not part of it.", 12.5, fill=C["muted"])
text(fx + 14, 402, "Blind spot: each tile of 16 px has a fit of its own, without the pixels in it and within 4 px around it, at all frames.", 12.5, fill=C["muted"])
text(fx + 14, 422, "So neither a pixel’s noise and events nor the growth of its spine enter its fit.", 12.5, fill=C["muted"])
for y in (150, 266, 391):
    path([(330, y), (fx - 3, y)])

# the network
ny = 470
rect(fx, ny, fw, 330, "#FFFFFF", C["blue"][1], 1.6)
text(fx + 14, ny + 23, "Network: reads movie ÷ fit", 14.5, "bold", C["blue"][1])
text(fx + fw - 14, ny + 23, "309,542 parameters", 12.5, "bold", C["blue"][1], "end")
box(fx + 14, ny + 38, 322, 92, "blue", "Past and future branches", ["t−270 … t−10 and t+10 … t+270, ±23 px;", "7 blocks each: 3 × 3 conv, temporal conv,", "pointwise"], "2 × 32 ch")
box(fx + 14, ny + 140, 322, 58, "purple", "The pixel’s own long window", ["mean and variance, 9 ≤ |dt| ≤ 262 frames"], "6 ch")
box(fx + 14, ny + 208, 322, 58, "olive", "Statistics encoder", ["three 3 × 3 conv layers; steers every block"], "24 ch")
text(fx + 14, ny + 289, "No half-planes and no pooled features: nothing in the network", 12.5, fill=C["muted"])
text(fx + 14, ny + 307, "sees the output frame. It gets that frame’s two fitted parts as numbers.", 12.5, fill=C["muted"])
box(fx + 380, ny + 78, 296, 76, "slate", "Pointwise fusion", ["98 → 64 → 32 channels,", "then 4 residual blocks"])
for y in (ny + 84, ny + 169, ny + 237):
    path([(fx + 336, y), (fx + 358, y), (fx + 358, ny + 116), (fx + 377, ny + 116)], arrow=y == ny + 84)
box(fx + 380, ny + 180, 296, 92, "slate", "Heads", ["own change; mix with the long window’s", "mean; noise; 2 gates: how much of the", "motion and the slow brightness counts"])
path([(fx + 528, ny + 154), (fx + 528, ny + 177)])
for y in (623, 731):
    path([(330, y), (fx - 3, y)])
path([(fx + 345, 446), (fx + 345, ny - 3)])
text(fx + 355, 463, "movie ÷ fit", 12.5, "bold", C["muted"])

# F0
ox, ow = 1100, 380
rect(ox, 104, ow, 150, C["slate"][1], C["slate"][1])
text(ox + ow / 2, 134, "F0 = mean image", 17, "bold", "#FFFFFF", "middle")
text(ox + ow / 2, 161, "× (1 + motion + slow brightness)", 17, "bold", "#FFFFFF", "middle")
text(ox + ow / 2, 188, "× own change", 17, "bold", "#FFFFFF", "middle")
text(ox + ow / 2, 214, "at every pixel and frame, in counts;", 12.5, fill="#FFFFFF", anchor="middle")
text(ox + ow / 2, 232, "with the noise variance σ² of the movie around it", 12.5, fill="#FFFFFF", anchor="middle")
path([(fx + fw, 180), (ox - 3, 180)])
path([(fx + fw, 690), (1080, 690), (1080, 224), (ox - 3, 224)])
rows = [("Part", "Means", "How fast"), ("motion", "the tissue moved", "every frame"), ("slow brightness", "blood, laser, bleaching", "> 3 s"),
        ("own change", "one structure: size,", "> 1 s"), ("", "expression, own bleaching", "")]
rect(ox, 276, ow, 150, "#FFFFFF", C["slate"][1])
for i, r in enumerate(rows):
    for dx, v in zip((12, 138, 305), r):
        text(ox + dx, 301 + i * 24 - (6 if i == 4 else 0), v, 12.5, "bold" if i == 0 or dx == 12 else "normal", C["slate"][1] if i == 0 else None)
text(ox, 452, "All parts are saved in the baseline file", 12.5, "bold")
text(ox, 470, "(fieldfit.read_components), with the two that are", 12.5)
text(ox, 488, "not in F0.", 12.5)
box(ox, 514, ow, 143, "gray", "Trained on", ["GFP recordings with injected events (known truth),", "simulated trials: motion, light, growing spines,",
                                               "synchronous events with spillover (known truth),", "real recordings where nothing is active.",
                                               "Only past and future enter the network, so it", "cannot copy an event into its own F0."])
box(ox, 674, ow, 126, "gray", "What it does not do", ["follow the growth of a single spine within a trial;", "follow sudden changes of light: they are in the",
                                                        "fast shared brightness;", "tell activity that lasts at one single spine from", "growth"])
text(20, 838, "Each pixel of F0 is made without the movie within ±8 frames of it (network) and without its surround of 4 px at any frame (fit).", 12.5, fill=C["muted"])
text(20, 858, "The mean image and the statistics maps hold all frames of the trial; each frame has a tiny weight in them.", 12.5, fill=C["muted"])
out.append("</svg>")
Path(OUT).write_text("\n".join(out), encoding="utf-8")
print("wrote", OUT)
