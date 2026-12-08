"""Generate CardioTwin app icons and splash mark from one geometry.

Requires Pillow (pip install pillow). Run from mobile/:
    python scripts/generate-brand-assets.py

The mark is two arterial traces: the upper one in arterial red, the lower in
porcelain. It reads as a twin pulse at home-screen size.
"""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"

INK = (19, 20, 24, 255)
INK_RAISED = (30, 31, 38, 255)
CREAM = (244, 239, 230, 255)
RED = (211, 40, 60, 255)

BASE = [
    (170, 520),
    (330, 520),
    (385, 390),
    (460, 690),
    (535, 450),
    (590, 520),
    (860, 520),
]
STROKE = 58


def scale_points(canvas: int, scale: float, dy: float = 0.0):
    """Map the 1024px geometry onto any supersampled canvas, centred."""
    f = canvas / 1024
    return [
        ((512 + (x - 512) * scale) * f, (512 + (y - 512 + dy) * scale) * f)
        for x, y in BASE
    ]


def draw_trace(draw: ImageDraw.ImageDraw, points, color, width: int):
    draw.line(points, fill=color, width=width, joint="curve")
    r = width // 2
    for x, y in (points[0], points[-1]):
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)


def radial_background(size: int) -> Image.Image:
    """Deep ink with a barely-there raised centre."""
    img = Image.new("RGBA", (size, size), INK)
    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(glow)
    cx = cy = size / 2
    max_r = size * 0.62
    steps = 180
    for i in range(steps, 0, -1):
        t = i / steps
        r = max_r * t
        a = int(16 * (1 - t) ** 1.7)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*INK_RAISED[:3], a))
    glow = glow.filter(ImageFilter.GaussianBlur(size * 0.045))
    return Image.alpha_composite(img, glow)


def mark_layer(size: int, scale: float, mono: bool = False) -> Image.Image:
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    width = max(1, int(STROKE * size / 1024 * scale))
    top = scale_points(size, scale, -95)
    bottom = scale_points(size, scale, 95)
    colors = (CREAM, CREAM) if mono else (RED, CREAM)
    draw_trace(d, top, colors[0], width)
    draw_trace(d, bottom, colors[1], width)
    return layer


def glow_layer(size: int, scale: float) -> Image.Image:
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    width = int(STROKE * size / 1024 * scale)
    draw_trace(d, scale_points(size, scale, -95), (*RED[:3], 190), width)
    return layer.filter(ImageFilter.GaussianBlur(size * 0.012))


def render_icon(size: int = 1024) -> Image.Image:
    s = size * 4
    img = radial_background(s)
    glow = glow_layer(s, 1.0)
    img = Image.alpha_composite(img, glow)
    img = Image.alpha_composite(img, mark_layer(s, 1.0))
    return img.resize((size, size), Image.LANCZOS)


def render_transparent(size: int, scale: float) -> Image.Image:
    s = size * 4
    layer = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    layer = Image.alpha_composite(layer, glow_layer(s, scale))
    layer = Image.alpha_composite(layer, mark_layer(s, scale))
    return layer.resize((size, size), Image.LANCZOS)


def render_monochrome(size: int = 1024) -> Image.Image:
    s = size * 4
    layer = mark_layer(s, 0.78, mono=True)
    # Monochrome icons are tinted by Android using the alpha channel.
    px = layer.load()
    for y in range(s):
        for x in range(s):
            r, g, b, a = px[x, y]
            if a:
                px[x, y] = (255, 255, 255, a)
    return layer.resize((size, size), Image.LANCZOS)


def render_favicon(size: int = 48) -> Image.Image:
    s = size * 16
    img = radial_background(s)
    d = ImageDraw.Draw(img)
    width = int(STROKE * s / 1024 * 0.95)
    draw_trace(d, scale_points(s, 0.95, 0), CREAM, width)
    # A short arterial accent at the apex keeps red in the mark at tiny sizes.
    accent = scale_points(s, 0.95, 0)[2:4]
    draw_trace(d, accent, RED, width)
    return img.resize((size, size), Image.LANCZOS)


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    render_icon().convert("RGB").save(ASSETS / "icon.png", optimize=True)
    render_transparent(1024, 0.86).save(ASSETS / "splash-icon.png", optimize=True)
    render_transparent(1024, 0.76).save(ASSETS / "android-icon-foreground.png", optimize=True)
    render_monochrome().save(ASSETS / "android-icon-monochrome.png", optimize=True)
    render_favicon().save(ASSETS / "favicon.png", optimize=True)
    print("Wrote brand assets to", ASSETS)


if __name__ == "__main__":
    main()
