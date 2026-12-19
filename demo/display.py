"""Display-only conversions for the BiSCI demo. Raw arrays stay unchanged."""

import numpy as np

from .engine import WAVELENGTHS

DEFAULT_BAND = 23  # Zero-based, 604 nm.


def band_image(cube, index):
    """Use the band center to choose an approximate visible hue."""
    wave = WAVELENGTHS[index]
    anchors = [440, 490, 510, 580, 645]
    hue = np.array(
        [
            np.interp(wave, anchors, values)
            for values in ([0, 0, 0, 1, 1], [0, 1, 1, 1, 0], [1, 1, 0, 0, 0])
        ],
        dtype=np.float32,
    )
    return np.rint(255 * hue * cube[..., index, None].clip(0, 1)).astype(np.uint8)


def measurement_image(measurement):
    peak = max(float(measurement.max()), 1e-8)
    return np.rint(255 * np.clip(measurement / peak, 0, 1)).astype(np.uint8)


def spectrum(record, index, pixel=None):
    """Plot either the spatial means or a selected (x, y) in the cropped cube."""
    if pixel is None:
        title = "Spatial mean"
        curves = [record[k].mean((0, 1), dtype=np.float64) for k in ("synthetic_hsi", "pred")]
    else:
        x, y = map(int, pixel)
        title = f"Pixel ({x}, {y})"
        curves = [record[k][y, x] for k in ("synthetic_hsi", "pred")]

    lo, hi = float(np.min(curves)), float(np.max(curves))
    pad = max((hi - lo) * 0.12, 0.005)
    lo, hi = lo - pad, hi + pad
    xs = np.interp(WAVELENGTHS, [450, 650], [51, 485])

    def height(value):
        return 158 - (value - lo) * 142 / (hi - lo)

    parts = [
        f'<div class="legend"><b>{title}</b><span>Synthetic HSI</span><span>Reconstruction</span></div>',
        '<svg viewBox="0 0 510 200" role="img" aria-label="Intensity by wavelength in nanometers">',
    ]
    for value in np.linspace(lo, hi, 5):
        y = height(value)
        parts.append(
            f'<path d="M51 {y}H485" class="rule"/>'
            f'<text x="43" y="{y + 4}" text-anchor="end">{value:.3f}</text>'
        )
    for wave in range(450, 651, 50):
        x = 51 + (wave - 450) * 434 / 200
        parts.append(f'<text x="{x}" y="176" text-anchor="middle">{wave}</text>')
    parts.append('<text x="268" y="196" text-anchor="middle">Wavelength (nm)</text>')
    parts.append(
        f'<path d="M{xs[index]} 10V158" stroke="currentColor" opacity=".45" stroke-dasharray="3 3"/>'
    )
    for curve, color in zip(curves, ["var(--ref)", "var(--pred)"]):
        points = " ".join(f"{x:.2f},{height(y):.2f}" for x, y in zip(xs, curve))
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.5" '
            f'stroke-linejoin="round" points="{points}"/>'
            f'<circle cx="{xs[index]}" cy="{height(curve[index])}" r="4" fill="{color}"/>'
        )
    return "".join(parts) + "</svg>"
