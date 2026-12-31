"""Architecture figure of the F0 network: inputs, branches, fusion, outputs, what the output at (t, r, c) sees, and
how it is trained. Drawn: the arm ``depth`` (docs/plan.md, "Depth in place of the modes"), the released
``iGluSnFR4f_80Hz_v2`` with one image of how each pixel changes with depth in place of the three shared modes.

usage: python architecture_figure.py [OUT.svg]   (default docs/figures/network_architecture.svg)

The numbers are written in by hand from the checkpoint's configuration (``model.ModelConfig``); the reach of the
branches is what the gradients of the trained network show. Update them here when the architecture changes. Box lines
that start with "+ " are drawn in bold, without the "+ " (what differs from the released network). A PNG for viewing:
    chrome --headless=new --hide-scrollbars --force-device-scale-factor=2 --window-size=1690,1170 \\
        --screenshot=OUT.png file:///.../OUT.svg
"""
import sys
from pathlib import Path
from xml.sax.saxutils import escape

OUT = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / "docs" / "figures" / "network_architecture.svg")
W, H = 1690, 1170
FONT = "Helvetica, Arial, sans-serif"

# palette: one hue per kind of context (fills light, strokes dark)
C = {
    "blue": ("#DCE8F7", "#2F5F9E"), "green": ("#DDF1E4", "#2C7A4B"), "orange": ("#FBE6CF", "#B5651D"),
    "purple": ("#ECE4F6", "#6B44A0"), "gray": ("#F2F3F5", "#5D6B7A"), "slate": ("#E8ECF1", "#34495E"),
    "olive": ("#F4F0CF", "#7A6400"), "pink": ("#FADFEA", "#A8326E"),
    "red": ("#F9D9D5", "#B03A2E"), "ink": "#1F2933", "muted": "#52606D",
}
out = []


def add(s):
    out.append(s)


def text(x, y, s, size=12, weight="normal", fill=None, anchor="start", italic=False, rotate=None):
    tr = f' transform="rotate({rotate} {x} {y})"' if rotate is not None else ""
    st = ' font-style="italic"' if italic else ""
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill or C["ink"]}" '
        f'text-anchor="{anchor}"{st}{tr}>{escape(s)}</text>')


def rect(x, y, w, h, fill, stroke, sw=1.2, rx=6, dash=None, opacity=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    o = f' fill-opacity="{opacity}"' if opacity is not None else ""
    add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"{o} '
        f'stroke="{stroke}" stroke-width="{sw}"{d}/>')


def line(x1, y1, x2, y2, stroke=None, sw=1.4, arrow=False, dash=None):
    m = ' marker-end="url(#arr)"' if arrow else ""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke or C["muted"]}" '
        f'stroke-width="{sw}"{m}{d}/>')


def box(x, y, w, h, color, title, lines, right=None, dash=None, size=11.8, step=15.6):
    f, s = C[color]
    rect(x, y, w, h, f, s, 1.4, 7, dash)
    text(x + 12, y + 20, title, 13, "bold", s)
    if right:
        text(x + w - 12, y + 20, right, 12, "bold", s, "end")
    for i, ln in enumerate(lines):
        new = ln.startswith("+ ")  # differs from the released network: bold, in the box's color
        text(x + 12, y + 38 + i * step, ln[2:] if new else ln, size, "bold" if new else "normal", s if new else C["ink"])


def tag(x, y, s, color):
    """A small label at (x, y) (its left, middle)."""
    w = 6.1 * len(s) + 12
    rect(x, y - 8, w, 16, C[color][0], C[color][1], 1, 8)
    text(x + w / 2, y + 4, s, 10.6, "bold", C[color][1], "middle")


add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
    f'font-family="{FONT}">')
add('<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
    f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{C["muted"]}"/></marker>'
    '<pattern id="hatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
    f'<rect width="5" height="5" fill="{C["red"][0]}"/><line x1="0" y1="0" x2="0" y2="5" stroke="{C["red"][1]}" '
    'stroke-width="1.6"/></pattern></defs>')
add(f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>')

# ---------------------------------------------------------------- title
text(20, 34, "SLAP2 F0 network with the depth map (arm “depth”, iGluSnFR4f, 80 Hz)", 21, "bold")
text(20, 56, "One forward pass gives the baseline F0 and the noise variance σ² of every pixel and frame. The output at (t, r, c) never "
     "sees the movie within ±8 frames and ±4 px of itself, so an event there cannot leak into its own baseline.", 12.8, fill=C["muted"])
text(20, 74, "Bold colored lines: what differs from the released iGluSnFR4f_80Hz_v2.", 12.8, fill=C["muted"])
for x, s in ((20, "1  Inputs"), (385, "2  Branches: each sees a different part of the data"),
             (893, "3  Fusion and outputs"), (1262, "4  What the output at (t, r, c) sees")):
    text(x, 102, s, 15, "bold")

# ---------------------------------------------------------------- 1 inputs
iw = 320
rect(20, 112, iw, 330, C["gray"][0], C["gray"][1], 1.3, 7)
text(32, 132, "Movie window", 13, "bold", C["gray"][1])
fx, fy, s, dx, dy = 62, 186, 88, 104, -40  # front face, side, depth offset (time)
fill, stroke = "#FFFFFF", "#5D6B7A"
add(f'<path d="M{fx},{fy} L{fx + dx},{fy + dy} L{fx + s + dx},{fy + dy} L{fx + s},{fy} z" fill="#E9EDF1" stroke="{stroke}"/>')
add(f'<path d="M{fx + s},{fy} L{fx + s + dx},{fy + dy} L{fx + s + dx},{fy + s + dy} L{fx + s},{fy + s} z" fill="#DDE3E9" stroke="{stroke}"/>')
rect(fx, fy, s, s, fill, stroke, 1.2, 0)
# loss region: central 192 of 732 frames, central 48 of 102 px
a0, a1, q = 270 / 732, 462 / 732, s * 48 / 102
ix, iy = fx + (s - q) / 2, fy + (s - q) / 2
for a in (a0, a1):
    rect(ix + a * dx, iy + a * dy, q, q, "none", C["blue"][1], 1.3, 0, "4 3")
for cx, cy in ((ix, iy), (ix + q, iy), (ix, iy + q), (ix + q, iy + q)):
    line(cx + a0 * dx, cy + a0 * dy, cx + a1 * dx, cy + a1 * dy, C["blue"][1], 1.1, dash="4 3")
text(fx + s / 2, fy + s + 16, "102 px", 11.2, anchor="middle", fill=C["muted"])
text(fx - 8, fy + s / 2, "102 px", 11.2, anchor="middle", fill=C["muted"], rotate=-90)
text(fx + s + dx / 2 - 4, fy + s + dy / 2 + 16, "732 frames (9 s)", 11.2, fill=C["muted"], rotate=-21)
text(32, 308, "loss on the central 192 frames × 48 × 48 px (dashed)", 11.2, fill=C["muted"])
text(32, 330, "5 channels at every voxel:", 11.8, "bold")
for i, c in enumerate(["movie ÷ trial scale (missing = 0)", "validity flag (imaged pixel, kept frame)", "mean image M ÷ scale (whole trial)",
                       "log variance factor (sampling of the pixel)", "log (variance map ÷ g · M): events add variance"]):
    y = 350 + i * 19
    add(f'<circle cx="40" cy="{y - 4}" r="7.5" fill="{C["slate"][0]}" stroke="{C["slate"][1]}"/>')
    text(40, y, str(i + 1), 10.4, "bold", C["slate"][1], "middle")
    text(55, y, c, 11.8)

box(20, 612, iw, 134, "olive", "Statistics maps: one value per pixel", [
    "from registration, whole trial, 21 channels:",
    "slow and fast variance beyond photon noise,",
    "skewness, photon variance, brightness; event size",
    "and activity share; sample counts; weights in the",
    "3 SVD components of the other trials,", "without their time courses"])
box(20, 760, iw, 176, "pink", "The whole field, every frame", [
    "the movie at all quiet pixels (tens of thousands)",
    "+ and one image: how much each pixel changes",
    "+ per µm of depth, from the reference stack,",
    "+ refined with the recording’s other trials;",
    "beside it the mean image (brightness), its",
    "gradients (sideways shift) and Laplacian (focus)",
    "+ no Z trace, no SVD time courses", "+ (v2: 3 SVD components of the other trials)"])
rect(20, 950, iw, 34, C["gray"][0], C["gray"][1], 1.3, 7)
text(32, 971, "Sub-pixel position of every frame", 12.4, "bold", C["gray"][1])

# ---------------------------------------------------------------- 2 branches
bx, bw, bus_in, bus_out = 385, 470, 362, 873
boxes = [  # y, h, color, title, channels, lines, context tag
    (112, 116, "blue", "Past branch", "32 ch",
     ["on means of 2 frames (40 Hz); 1×1×1 conv 5 → 32, then 7 residual blocks:",
      "per-frame 3×3 conv, dilation 1, 1, 1, 1, 2, 2, 4 (blocks 3–7 at ½ resolution),",
      "causal temporal conv, kernel 3, dilation 1, 1, 2, 4, 8, 16, 32,",
      "pointwise block x + α · W₂ GELU(W₁ x), 32 → 64 → 32.",
      "Sees frames t−270 … t−10, ±23 px"], True),
    (238, 36, "blue", "Future branch: the same, reversed (t+10 … t+270)", "32 ch", [], True),
    (284, 116, "green", "Half-plane branches × 4, one per direction", "4 × 24 ch",
     ["at 80 Hz; 1×1×1 conv 5 → 24, then 3 residual blocks at ½ resolution:",
      "2×3 conv that sees one side only (dilation 1, 2, 4), temporal conv",
      "(dilation 4, 8, 16), pointwise block 24 → 48 → 24. Together the four see",
      "every pixel outside the hidden box, 5 to 21 px away, in frames",
      "t−28 … t+28, the output frame too: fast local changes"], True),
    (410, 84, "orange", "Pooled same-frame features", "8 + 8 ch",
     ["fractional deviation Σ(movie − M) / ΣM over squares of half-width 8, 16, 32 px",
      "and the whole window, minus the box, in frame t and over t−3 … t+4;",
      "once plain, once with active pixels weighing less"], False),
    (504, 84, "purple", "The pixel’s own long window", "6 ch",
     ["mean W̄ and variance of its movie over 9 ≤ |dt| ≤ 262 (relative to M and to",
      "photon noise), share of that window with data; log M, variance ratio and",
      "variance factor"], False),
    (612, 100, "olive", "Statistics encoder", "24 ch",
     ["three 3×3 conv layers turn the 21 maps into 24 numbers per pixel, the context.",
      "It scales and shifts the features after every block of the parts marked “context”:",
      "the network can treat a pixel with many events, few samples or much",
      "movement differently. Constant in time"], False),
    (760, 146, "pink", "Changes that the whole field shares", "11 ch",
     ["Every frame is fitted over the quiet pixels outside the pixel’s own box:",
      "+ change = brightness · M + depth · depth map + shift · ∇M + focus · ∇²M",
      "Each part times this pixel’s own weight is a predicted change of its F0:",
      "+ depth, and shift with focus: in frame t and over t−3 … t+4;",
      "+ brightness: only slowly, averaged over 0.5 and 2 s (SD), so that slow waves",
      "+ and evoked responses are not offered as baseline",
      "and the noise of the three, and how many trials the map comes from"], False),
]
for y, h, col, title, right, lines, ctx in boxes:
    box(bx, y, bw, h, col, title, lines, right)
    if ctx:
        tag(bx + bw - 12 - 7.2 * len(right) - 62, y + 16 + (2 if h < 40 else 0), "context", "olive")
    line(bx + bw, y + h / 2, bus_out, y + h / 2, sw=1.6)
    if y < 600:
        line(bus_in, y + h / 2, bx - 2, y + h / 2, arrow=True)
rect(bx, 950, bw, 34, C["gray"][0], C["gray"][1], 1.3, 7)
text(bx + 12, 971, "How much interpolation blurs the frame (rows, columns)", 12.4, "bold", C["gray"][1])
text(bx + bw - 12, 971, "2 ch", 12, "bold", C["gray"][1], "end")
line(20 + iw, 277, bus_in, 277, sw=1.6)
line(bus_in, 170, bus_in, 546, sw=1.6)
for y in (662, 833, 967):
    line(20 + iw, y, bx - 2, y, sw=1.6, arrow=True)
line(bx + bw, 967, bus_out, 967, sw=1.6)
line(bus_out, 150, bus_out, 967, sw=1.6)

# ---------------------------------------------------------------- 3 fusion and outputs
fx0, fw = 893, 330
line(bus_out, 150, fx0 - 2, 150, arrow=True)
box(fx0, 120, fw, 60, "slate", "Concatenate at every voxel", ["219 channels"])
line(fx0 + fw / 2, 180, fx0 + fw / 2, 200, arrow=True)
box(fx0, 202, fw, 76, "slate", "Pointwise fusion", ["1×1×1 conv 219 → 64, GELU", "1×1×1 conv 64 → 32, GELU"])
line(fx0 + fw / 2, 278, fx0 + fw / 2, 298, arrow=True)
box(fx0, 300, fw, 84, "slate", "4 pointwise residual blocks",
    ["each x + α · W₂ GELU(W₁ x), 32 → 64 → 32:", "nonlinear, but without any further reach,", "so the hidden box stays hidden"])
tag(fx0 + fw - 68, 316, "context", "olive")
hw, gap = 75, 10
hx = [fx0 + i * (hw + gap) for i in range(4)]
for x, (nm, sub, col) in zip(hx, (("mix m", "32 → 1", "slate"), ("correct. c", "32 → 1", "slate"), ("6 gates a", "32 → 6", "pink"), ("noise v", "32 → 1", "slate"))):
    line(fx0 + fw / 2, 384, x + hw / 2, 412, arrow=True)
    rect(x, 414, hw, 44, C[col][0], C[col][1], 1.3, 6)
    text(x + hw / 2, 432, nm, 11.8, "bold", C[col][1], "middle")
    text(x + hw / 2, 449, sub, 10.6, fill=C["muted"], anchor="middle")
    line(x + hw / 2, 458, x + hw / 2, 480, arrow=True)
rect(fx0, 482, fw, 196, "#FFFFFF", C["slate"][1], 1.3, 7)
eq = [("base = M + tanh(m) · (W̄ − M)", "between the mean image and the pixel’s own window", "ink"),
      ("k = c + Σ aᵢ · sᵢ", "sᵢ: slow brightness (2), depth (2), shift and focus (2)", "pink"),
      ("F0 = base · exp(0.7 · tanh(k / 0.7))", "a correction of ×0.5 … ×2 at most", "ink"),
      ("σ² = (g · F0 + floor) · exp(3 · tanh(v / 3))", "photon noise, corrected", "ink")]
for i, (e, note, col) in enumerate(eq):
    text(fx0 + 12, 506 + i * 45, e, 13.2, "bold", C[col][1] if col != "ink" else None)
    text(fx0 + 12, 523 + i * 45, note, 11.4, fill=C["muted"])
line(fx0 + fw / 2, 678, fx0 + fw / 2, 698, arrow=True)
rect(fx0, 700, fw, 80, C["slate"][1], C["slate"][1], 1.3, 7)
text(fx0 + fw / 2, 724, "Outputs at every pixel and frame", 13.5, "bold", "#FFFFFF", "middle")
text(fx0 + fw / 2, 745, "F0 (t, r, c): baseline, counts", 12.6, fill="#FFFFFF", anchor="middle")
text(fx0 + fw / 2, 764, "σ² (t, r, c): noise variance, counts²", 12.6, fill="#FFFFFF", anchor="middle")
for i, ln in enumerate(["437,698 parameters.", "M, the maps and the slow brightness hold every frame or pixel,", "the hidden ones too, but each with a tiny weight:", "a negligible leak.",
                        "g: photon gain of the trial (variance per count).", "Without a reference stack the depth part is 0; the rest", "works as before."]):
    text(fx0, 804 + i * 16.5, ln, 11.6, fill=C["muted"])

# ---------------------------------------------------------------- 4 what the output sees
px0, pw = 1302, 365  # plot x range


def tr_panel(y0, h, t_rng, r_rng, title, ticks_t, ticks_r):
    """Time (x) by row (y) slice through the output's column; t_rng, r_rng half-ranges."""
    cx, cy = px0 + pw / 2, y0 + h / 2
    sx, sy = pw / (2 * t_rng), h / (2 * r_rng)
    X = lambda t: cx + t * sx  # noqa: E731
    Y = lambda r: cy - r * sy  # noqa: E731
    add(f'<clipPath id="clip{int(y0)}"><rect x="{px0}" y="{y0}" width="{pw}" height="{h}"/></clipPath>')
    rect(px0, y0, pw, h, "#F7F8FA", "#B8C0CA", 1, 0)
    add(f'<g clip-path="url(#clip{int(y0)})">')

    def reg(t0, t1, r0, r1, col, op=1.0):
        rect(X(t0), Y(r1), X(t1) - X(t0), Y(r0) - Y(r1), C[col][0], C[col][1], 0.9, 0, opacity=op)
    reg(-270, -10, -23, 23, "blue")
    reg(10, 270, -23, 23, "blue")
    for r0, r1 in ((5, 21), (-21, -5)):
        reg(-28, 28, r0, r1, "green", 0.92)
    for r0, r1 in ((5, 51), (-51, -5)):
        reg(-3, 4, r0, r1, "orange")
    for t0, t1 in ((-262, -9), (9, 262)):
        add(f'<rect x="{X(t0):.1f}" y="{Y(0.5):.1f}" width="{X(t1) - X(t0):.1f}" height="{max(Y(-0.5) - Y(0.5), 2.2):.1f}" '
            f'fill="{C["purple"][1]}"/>')
    add('</g>')
    rect(X(-8), Y(4), X(8) - X(-8), Y(-4) - Y(4), "url(#hatch)", C["red"][1], 1.4, 0)
    add(f'<circle cx="{X(0):.1f}" cy="{Y(0):.1f}" r="2.6" fill="{C["ink"]}"/>')
    for t, lab in ticks_t:
        line(X(t), y0 + h, X(t), y0 + h + 4, "#8A94A0", 1)
        text(X(t), y0 + h + 16, lab, 10.2, fill=C["muted"], anchor="middle")
    for r, lab in ticks_r:
        line(px0 - 4, Y(r), px0, Y(r), "#8A94A0", 1)
        text(px0 - 7, Y(r) + 3.5, lab, 10.2, fill=C["muted"], anchor="end")
    text(px0, y0 - 8, title, 12, "bold")
    text(px0 - 36, cy, "row offset (px)", 10.2, fill=C["muted"], anchor="middle", rotate=-90)
    return X, Y


tr_panel(132, 132, 270, 51, "a  Time × row through the output’s column: the whole window",
         [(-270, "t−270"), (-128, "−128"), (0, "t"), (128, "+128"), (270, "t+270")],
         [(51, "51"), (23, "23"), (0, "0"), (-23, "−23"), (-51, "−51")])
text(px0 + pw / 2, 298, "frames", 10.6, fill=C["muted"], anchor="middle")
X, Y = tr_panel(334, 178, 40, 26, "b  Zoom on the output: frames t−40 … t+40, rows ±26",
                [(-40, "−40"), (-28, "−28"), (-10, "−10"), (0, "t"), (10, "+10"), (28, "+28"), (40, "+40")],
                [(21, "21"), (5, "5"), (0, "0"), (-5, "−5"), (-21, "−21")])
text(px0 + pw / 2, 546, "frames", 10.6, fill=C["muted"], anchor="middle")
# annotate the zoom
rect(X(-8) - 126, Y(4) - 47, 124, 32, "#FFFFFF", "#FFFFFF", 0, 3, opacity=0.9)
text(X(-8) - 4, Y(4) - 34, "hidden box", 10.8, "bold", C["red"][1], "end")
text(X(-8) - 4, Y(4) - 21, "|dt| ≤ 8, |dr|, |dc| ≤ 4", 10.6, fill=C["red"][1], anchor="end")
line(X(-8) - 2, Y(4) - 18, X(-5), Y(4) - 1, C["red"][1], 1)

# c: rows x columns at frame t: the field, the window in it
text(px0, 584, "c  In frame t: the window, and the whole field around it", 12, "bold")
rect(px0, 594, pw, 212, C["pink"][0], C["pink"][1], 1.2, 0, opacity=0.55)
cs, cyc = 170, 612  # the window's side and top
wx = px0 + 18
ccx = wx + cs / 2
sxy = cs / 102
P = lambda r, c: (ccx + c * sxy, cyc + cs / 2 - r * sxy)  # noqa: E731
rect(wx, cyc, cs, cs, "#F7F8FA", "#B8C0CA", 1, 0)
x1, y1 = P(21, -21)
rect(x1, y1, 42 * sxy, 42 * sxy, C["green"][0], C["green"][1], 1, 0)
for hwid in (8, 16, 32):
    xa, ya = P(hwid, -hwid)
    rect(xa, ya, 2 * hwid * sxy, 2 * hwid * sxy, "none", C["orange"][1], 1.3, 0, "4 3")
xb, yb = P(4, -4)
rect(xb, yb, 8 * sxy, 8 * sxy, "url(#hatch)", C["red"][1], 1.4, 0)
cx_, cy_ = P(0, 0)
add(f'<circle cx="{cx_:.1f}" cy="{cy_:.1f}" r="2.2" fill="{C["ink"]}"/>')
for (dxa, dya), lab in (((0, -1), "↑"), ((0, 1), "↓"), ((-1, 0), "←"), ((1, 0), "→")):
    text(cx_ + dxa * 26, cy_ + dya * 26 + 4, lab, 13, "bold", C["green"][1], "middle")
xr = wx + cs + 14
for i, (col, ln) in enumerate([("green", "four half-plane views:"), ("green", "all pixels outside the"), ("green", "box, up to 21 px away"),
                               ("orange", "dashed: pool squares,"), ("orange", "and the whole window"),
                               ("pink", "pink: the whole field;"), ("pink", "its quiet pixels give"), ("pink", "depth, shift, focus and"), ("pink", "slow brightness")]):
    text(xr, cyc + 14 + i * 16.5 + (7 if i > 2 else 0) + (7 if i > 4 else 0), ln, 11.2, "bold" if i > 4 else "normal", C[col][1])
text(px0 + pw / 2, 800, "the field: up to 800 × 1280 px, not to scale", 10.8, fill=C["pink"][1], anchor="middle")

# legend
items = [("blue", "past and future branches"), ("green", "half-plane branches"), ("orange", "pooled features"),
         ("purple", "the pixel’s own long window"), ("pink", "changes shared by the field"), ("red", "hidden: never seen")]
for i, (col, lab) in enumerate(items):
    xx, yy = px0 + (i % 2) * 190, 832 + (i // 2) * 20
    if col == "red":
        rect(xx, yy - 10, 14, 11, "url(#hatch)", C["red"][1], 1.1, 0)
    else:
        rect(xx, yy - 10, 14, 11, C[col][0], C[col][1], 1.1, 0)
    text(xx + 20, yy, lab, 11.4)

# ---------------------------------------------------------------- training strip
rect(20, 1004, W - 40, 150, "#FAFBFC", "#B8C0CA", 1.1, 8)
text(36, 1027, "Training", 14, "bold")
tl = [
    "Windows (second stage): 40% real recordings, 35% GFP recordings with injected events, 25% simulated trials rendered from the recordings’ own geometry and statistics.",
    "Targets: the known baseline where events are injected or simulated; movie − GIAnT’s activity in real recordings, without the active pixels and the 2 s at a trial’s ends.",
    "+ New for “depth”: synchronous bursts and up-states with diffuse spillover count as activity; laser, blood, row and depth changes count as F0; real moments with many sources active at once are left out.",
    "Loss: squared error over the photon variance at M (minimized by the conditional mean, so F0 is unbiased at any brightness) + 0.1 × Gaussian negative log-likelihood for σ².",
    "Started from v1 trained further with very bright objects, which never had SVD time courses; then 1,639 + 1,346 steps, 5.6 h on Code Ocean.",
]
for i, ln in enumerate(tl):
    b = ln.startswith("+ ")
    text(36, 1049 + i * 21, ln[2:] if b else ln, 12, "bold" if b else "normal", C["pink"][1] if b else None)
add("</svg>")
Path(OUT).write_text("\n".join(out), encoding="utf-8")
print("wrote", OUT)
