import io
import json
from dataclasses import dataclass

import numpy as np
from PIL import Image
import streamlit as st


APP_NAME = "PaletteForge"


@dataclass(frozen=True)
class PaletteResult:
    colors_rgb: list[tuple[int, int, int]]
    colors_hex: list[str]


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    r, g, b = rgb
    return f"#{r:02X}{g:02X}{b:02X}"


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    # WCAG relative luminance (approx)
    r, g, b = [c / 255.0 for c in rgb]

    def _to_linear(x: float) -> float:
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4

    r_l, g_l, b_l = _to_linear(r), _to_linear(g), _to_linear(b)
    return 0.2126 * r_l + 0.7152 * g_l + 0.0722 * b_l


def _best_text_color(bg_rgb: tuple[int, int, int]) -> str:
    # Choose black/white for readability
    return "#000000" if _relative_luminance(bg_rgb) > 0.45 else "#FFFFFF"


def _kmeans_numpy(
    pixels: np.ndarray,
    k: int,
    iters: int = 10,
    seed: int = 42,
) -> np.ndarray:
    """
    Minimal k-means implementation to avoid heavy deps.
    pixels: (N, 3) float32 array in [0,255]
    returns: (k, 3) float32 centroids
    """
    rng = np.random.default_rng(seed)
    n = pixels.shape[0]
    if n == 0:
        return np.zeros((k, 3), dtype=np.float32)

    # Init: pick k random pixels
    init_idx = rng.choice(n, size=k, replace=(n < k))
    centroids = pixels[init_idx].copy()

    for _ in range(iters):
        # Assign
        # distances: (N, k)
        distances = ((pixels[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        labels = distances.argmin(axis=1)

        # Update
        new_centroids = centroids.copy()
        for i in range(k):
            mask = labels == i
            if mask.any():
                new_centroids[i] = pixels[mask].mean(axis=0)
            else:
                # Re-seed empty cluster
                new_centroids[i] = pixels[rng.integers(0, n)]

        # Early stop
        if np.allclose(new_centroids, centroids, atol=1e-2):
            centroids = new_centroids
            break
        centroids = new_centroids

    return centroids


@st.cache_data(show_spinner=False)
def extract_palette(
    image_bytes: bytes,
    k: int,
    sample_max_pixels: int = 40000,
    resize_max_side: int = 720,
) -> PaletteResult:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Downscale for speed, preserve aspect ratio
    w, h = img.size
    scale = min(1.0, resize_max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)))

    arr = np.array(img, dtype=np.uint8)
    pixels = arr.reshape(-1, 3)

    # Random sample to cap compute
    if pixels.shape[0] > sample_max_pixels:
        rng = np.random.default_rng(7)
        idx = rng.choice(pixels.shape[0], size=sample_max_pixels, replace=False)
        pixels = pixels[idx]

    pixels_f = pixels.astype(np.float32)
    centroids = _kmeans_numpy(pixels_f, k=k, iters=12)

    # Sort by "prominence": nearest-pixel counts
    distances = ((pixels_f[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    labels = distances.argmin(axis=1)
    counts = np.bincount(labels, minlength=k)
    order = np.argsort(-counts)
    centroids = centroids[order]

    colors_rgb = [tuple(int(x) for x in c.clip(0, 255)) for c in centroids]
    colors_hex = [_rgb_to_hex(c) for c in colors_rgb]
    return PaletteResult(colors_rgb=colors_rgb, colors_hex=colors_hex)


def build_css_variables(colors_hex: list[str], prefix: str = "pf") -> str:
    lines = [":root {"]
    for i, hx in enumerate(colors_hex, start=1):
        lines.append(f"  --{prefix}-{i}: {hx};")
    lines.append("}")
    return "\n".join(lines)


def build_json(colors_rgb: list[tuple[int, int, int]], colors_hex: list[str]) -> str:
    payload = {
        "colors": [
            {"rgb": {"r": r, "g": g, "b": b}, "hex": hx}
            for (r, g, b), hx in zip(colors_rgb, colors_hex)
        ]
    }
    return json.dumps(payload, indent=2)


def render_palette(colors_rgb: list[tuple[int, int, int]], colors_hex: list[str]) -> None:
    cols = st.columns(len(colors_hex))
    for col, rgb, hx in zip(cols, colors_rgb, colors_hex):
        text = _best_text_color(rgb)
        col.markdown(
            f"""
            <div style="
              background:{hx};
              border-radius:14px;
              padding:18px 12px;
              height:120px;
              display:flex;
              flex-direction:column;
              justify-content:flex-end;
              box-shadow:0 10px 24px rgba(0,0,0,0.12);
              border: 1px solid rgba(255,255,255,0.25);
            ">
              <div style="color:{text}; font-weight:700; font-size:16px; line-height:1.2">{hx}</div>
              <div style="color:{text}; opacity:0.9; font-size:12px">rgb{rgb}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


st.set_page_config(
    page_title=f"{APP_NAME} — Image Palette Generator",
    page_icon="🎨",
    layout="wide",
)

st.title(f"{APP_NAME} — Image Palette & CSS Generator")
st.caption("Upload an image → get a clean color palette + ready-to-use CSS variables.")

with st.sidebar:
    st.subheader("Settings")
    k = st.slider("Number of colors", min_value=3, max_value=12, value=6, step=1)
    css_prefix = st.text_input("CSS variable prefix", value="pf", max_chars=20)
    st.divider()
    st.markdown(
        """
**Tips**
- Use a clean screenshot or product image for best results.
- Try fewer colors (3–5) for minimal palettes.
        """.strip()
    )

uploaded = st.file_uploader(
    "Upload an image (png/jpg/webp)",
    type=["png", "jpg", "jpeg", "webp"],
)

if not uploaded:
    st.info("Upload an image to generate a palette.")
    st.stop()

image_bytes = uploaded.getvalue()

left, right = st.columns([1, 1])
with left:
    st.subheader("Preview")
    st.image(image_bytes, use_container_width=True)

with st.spinner("Extracting palette…"):
    result = extract_palette(image_bytes=image_bytes, k=k)

with right:
    st.subheader("Palette")
    render_palette(result.colors_rgb, result.colors_hex)

st.divider()

css_text = build_css_variables(result.colors_hex, prefix=css_prefix.strip() or "pf")
json_text = build_json(result.colors_rgb, result.colors_hex)

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("CSS variables")
    st.code(css_text, language="css")
    st.download_button(
        "Download CSS",
        data=css_text.encode("utf-8"),
        file_name=f"{APP_NAME.lower()}_palette.css",
        mime="text/css",
    )

with col_b:
    st.subheader("JSON")
    st.code(json_text, language="json")
    st.download_button(
        "Download JSON",
        data=json_text.encode("utf-8"),
        file_name=f"{APP_NAME.lower()}_palette.json",
        mime="application/json",
    )

st.divider()
st.markdown(
    """
**Made for BuiltWithTRAE weekly Show & Tell**

If you share this project, include:
- Project Link (Streamlit Cloud / repo)
- Project Demo (GIF/video/screenshot)
- How TRAE helped you build it
    """.strip()
)

