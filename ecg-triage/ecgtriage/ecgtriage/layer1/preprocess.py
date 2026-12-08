"""Layer 1 - image preprocessing and waveform mask (manuscript Section 3.6).

Steps: PDF -> 300-dpi raster; page crop to the largest contour; adaptive gamma (Eq. 1); Fourier
suppression of periodic grid peaks; CLAHE blended with the original (Eq. 2); regional adaptive
thresholding on a 4 x 4 grid of sub-regions (Otsu if local SD > 30, else Sauvola, Eq. 3); and the
four-term mask confidence score (Eq. 4). All parameters are in PARAMS and can be overridden.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from skimage.filters import threshold_otsu, threshold_sauvola

PARAMS = {"blend": 0.7, "clahe_clip": 2.0, "clahe_tile": 8, "regions": 4, "sd_otsu": 30.0,
          "sauvola_k": 0.2, "sauvola_R": 128, "sauvola_window": 25, "fft_peak_z": 6.0, "fft_r0": 0.03,
          "w_cov": 0.4, "w_cont": 0.3, "w_contr": 0.2, "w_grid": 0.1, "conf_cutoff": 0.5}


def load_image(path: str | Path) -> np.ndarray:
    path = str(path)
    if path.lower().endswith(".pdf"):
        import fitz  # PyMuPDF
        page = fitz.open(path)[0]
        pix = page.get_pixmap(dpi=300)
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3]
        return img.copy()
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """Maximum-channel grayscale: coloured grid lines become nearly white while dark traces stay dark."""
    return rgb.max(axis=2).astype(np.uint8)


def crop_page(rgb: np.ndarray):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    inv = 255 - g
    _, th = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return rgb, (0, 0, rgb.shape[1], rgb.shape[0])
    x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    if w * h < 0.25 * rgb.shape[0] * rgb.shape[1]:     # largest contour is not the page: keep everything
        return rgb, (0, 0, rgb.shape[1], rgb.shape[0])
    return rgb[y:y + h, x:x + w], (x, y, w, h)


def adaptive_gamma(g: np.ndarray) -> np.ndarray:
    mu = float(g.mean())
    if mu < 10:
        gamma = 2.0
    elif mu > 245:
        gamma = 0.5
    else:
        gamma = float(np.clip(np.log(0.5) / np.log(mu / 255.0), 0.5, 2.0))
    lut = (255.0 * (np.arange(256) / 255.0) ** gamma).clip(0, 255).astype(np.uint8)
    return cv2.LUT(g, lut)


def fft_grid_removal(g: np.ndarray, z=6.0, r0=0.03) -> np.ndarray:
    """Suppress sharp periodic peaks (the grid) in the 2-D spectrum, protecting the centre and the
    low-frequency disc that carries the waveform shape."""
    f = np.fft.fftshift(np.fft.fft2(g.astype(np.float32)))
    mag = np.log1p(np.abs(f))
    H, W = g.shape
    yy, xx = np.ogrid[:H, :W]
    r = np.hypot((yy - H / 2) / H, (xx - W / 2) / W)
    protect = r < r0
    bg = cv2.GaussianBlur(mag, (0, 0), 3)
    resid = mag - bg
    thr = resid[~protect].mean() + z * resid[~protect].std()
    peaks = (resid > thr) & ~protect
    peaks = cv2.dilate(peaks.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    f[peaks] = np.expm1(bg[peaks]) * np.exp(1j * np.angle(f[peaks]))   # notch to the local background level
    out = np.real(np.fft.ifft2(np.fft.ifftshift(f)))
    return np.clip(out, 0, 255).astype(np.uint8)


def clahe_blend(g: np.ndarray, blend=0.7, clip=2.0, tile=8) -> np.ndarray:
    c = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(g)
    return cv2.addWeighted(c, blend, g, 1 - blend, 0)


def regional_threshold(g: np.ndarray, prm: dict) -> np.ndarray:
    """Binary mask (1 = waveform) from 4 x 4 independently thresholded regions."""
    H, W = g.shape
    n = prm["regions"]
    mask = np.zeros_like(g, np.uint8)
    inv = 255 - g
    floor = max(40.0, 0.45 * float(np.percentile(inv, 99.7)))   # trace pixels are the darkest on the page
    for i in range(n):
        for j in range(n):
            ys, ye = i * H // n, (i + 1) * H // n
            xs, xe = j * W // n, (j + 1) * W // n
            reg = inv[ys:ye, xs:xe]
            if reg.size == 0 or reg.max() == reg.min():
                continue
            if reg.std() > prm["sd_otsu"]:
                t = threshold_otsu(reg)
            else:
                w = prm["sauvola_window"] | 1
                t = threshold_sauvola(reg, window_size=w, k=prm["sauvola_k"], r=prm["sauvola_R"])
            # the trace is the dark minority; require a minimum darkness to avoid flagging paper texture
            mask[ys:ye, xs:xe] = ((reg > t) & (reg > floor)).astype(np.uint8)
    return mask


def suppress_lines(g: np.ndarray, frac=0.15) -> np.ndarray:
    """Morphological suppression of residual grid lines: structures that are straight and longer than
    `frac` of the page width (~40 mm) are grid lines (a trace is never flat for that long); they are
    estimated by opening the inverted image with long horizontal/vertical kernels and subtracted."""
    inv = 255 - g
    L = max(15, int(frac * g.shape[1]))
    h = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1)))
    v = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, L)))
    out = inv.astype(np.int16) - np.maximum(h, v).astype(np.int16)
    return (255 - np.clip(out, 0, 255)).astype(np.uint8)


def confidence(mask: np.ndarray, g: np.ndarray, prm: dict) -> dict:
    H, W = mask.shape
    cols = mask.any(axis=0).mean()                       # share of columns that contain waveform
    s_cov = float(np.clip(cols / 0.9, 0, 1))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    area = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([0])
    tot = max(1, area.sum())
    s_cont = float(area[area >= 0.005 * tot].sum() / tot)  # mass in large (continuous) components
    fg = g[mask > 0]
    bgp = g[mask == 0]
    s_contr = float(np.clip((bgp.mean() - fg.mean()) / 255.0, 0, 1)) if fg.size and bgp.size else 0.0
    lines = cv2.HoughLinesP(mask * 255, 1, np.pi / 2, threshold=200, minLineLength=int(0.3 * W), maxLineGap=3)
    if lines is None:
        s_grid = 0.0
    else:
        lm = np.zeros_like(mask)
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            cv2.line(lm, (x1, y1), (x2, y2), 1, 1)
        s_grid = float((lm & mask).sum() / max(1, mask.sum()))
    C = prm["w_cov"] * s_cov + prm["w_cont"] * s_cont + prm["w_contr"] * s_contr - prm["w_grid"] * s_grid
    return {"C": float(C), "S_cov": s_cov, "S_cont": s_cont, "S_contr": s_contr, "S_grid": s_grid}


def run(path_or_rgb, params: dict | None = None) -> dict:
    prm = {**PARAMS, **(params or {})}
    rgb = load_image(path_or_rgb) if isinstance(path_or_rgb, (str, Path)) else path_or_rgb
    if min(rgb.shape[:2]) < 64:
        return {"ok": False, "reason": "image too small", "C": 0.0}
    page, box = crop_page(rgb)
    g0 = to_gray(page)
    g = adaptive_gamma(g0)
    g = fft_grid_removal(g, prm["fft_peak_z"], prm["fft_r0"])
    g = clahe_blend(g, prm["blend"], prm["clahe_clip"], prm["clahe_tile"])
    g = suppress_lines(g)
    mask = regional_threshold(g, prm)
    conf = confidence(mask, g, prm)
    return {"ok": bool(mask.mean() >= 0.002), "mask": mask, "page": page, "gray": g0, "box": box,
            "flag_review": conf["C"] < prm["conf_cutoff"], **conf}
