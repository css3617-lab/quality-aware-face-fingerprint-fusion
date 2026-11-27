"""Block diagram of the proposed QAG-W framework (results/figures/fig0_framework.png)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "results", "figures", "fig0_framework.png")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
INK, MUTED = "#0b0b0b", "#52514e"
FACE, FP, PROP, NEUT = "#2a78d6", "#eb6834", "#1baf7a", "#f3f2ee"

fig, ax = plt.subplots(figsize=(11, 4.6))
ax.set_xlim(0, 110), ax.set_ylim(-3, 46), ax.axis("off")


def box(x, y, w, h, text, edge, fill="#ffffff", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", lw=1.4,
                                edgecolor=edge, facecolor=fill))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK, fontsize=8.6,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(x1, y1, x2, y2, color=MUTED):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, shrinkA=2, shrinkB=2))


# face branch (top)
box(1, 31, 13, 9, "Face probe /\ngallery image", FACE)
box(19, 31, 17, 9, "SCRFD detection\n+ 5-point alignment", FACE)
box(41, 31, 17, 9, "ArcFace R50\n512-d embedding\ncosine score $s_f$", FACE)
box(19, 23, 17, 5.5, "Face quality $q_f$\n(sharpness, occlusion)", FACE, NEUT)
# fingerprint branch (bottom)
box(1, 2, 13, 9, "Fingerprint\nimpressions", FP)
box(19, 2, 17, 9, "FingerNet\norientation, mask,\nminutiae", FP)
box(41, 2, 17, 9, "Local-structure\nalignment + pairing\nscore $s_p$", FP)
box(19, 14.5, 17, 5.5, "Fingerprint quality $q_p$\n(#minutiae)", FP, NEUT)
for (a, b) in [((14, 35.5), (19, 35.5)), ((36, 35.5), (41, 35.5)), ((14, 6.5), (19, 6.5)), ((36, 6.5), (41, 6.5))]:
    arrow(*a, *b)
arrow(27.5, 31, 27.5, 28.5)
arrow(27.5, 11, 27.5, 14.5)
# fusion block
ax.add_patch(FancyBboxPatch((63, 3), 32, 39, boxstyle="round,pad=0.4,rounding_size=1.5", lw=1.6,
                            edgecolor=PROP, facecolor="#e8f6f0"))
ax.text(79, 39.6, "QAG-W fusion (proposed)", ha="center", va="center", fontsize=9.5, fontweight="bold", color=INK)
box(65, 27, 28, 9, "Quality-conditioned Z-norm\n$z = (s-\\mu_{c})/\\sigma_{c}$,  condition $c$ from $q$", PROP)
box(65, 15, 28, 9, "Quality gate\n$w_p = \\sigma(\\theta_0 + \\boldsymbol{\\theta}^{\\top}\\mathbf{q})$", PROP)
box(65, 5, 28, 7, "$S = (1-w_p)\\,z_f + w_p\\,z_p$", PROP, bold=True)
arrow(58, 35.5, 65, 33)
arrow(58, 6.5, 65, 28.5)
arrow(36, 25.7, 65, 21)
arrow(36, 17.2, 65, 17.5)
arrow(79, 27, 79, 24)
arrow(79, 15, 79, 12)
box(99, 5, 10, 7, "Accept /\nreject,\nrank", MUTED)
arrow(93, 8.5, 99, 8.5)
ax.text(79, -1.6, "$\\theta$ learned end-to-end on DEV (class-balanced logistic loss)", ha="center", fontsize=7.8,
        color=MUTED)
fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
print(OUT)
