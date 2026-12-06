from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

UPSCALE = 2.5
MAX_SIDE = 1600
MIN_CROP_SIDE = 200


def autocrop_saliency(img: Image.Image) -> Image.Image:
    rgb = np.asarray(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    blur = cv2.GaussianBlur(gray, (15, 15), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < (img.width * img.height * 0.1):
        return img

    rect = cv2.minAreaRect(largest)
    (cx, cy), (w, h), angle = rect
    if angle < -45:
        angle = 90 + angle
        w, h = h, w

    rotated_img = img.rotate(angle, expand=True, resample=Image.BICUBIC)

    rgb_rot = np.asarray(rotated_img.convert("RGB"))
    gray_rot = cv2.cvtColor(rgb_rot, cv2.COLOR_RGB2GRAY)
    blur_rot = cv2.GaussianBlur(gray_rot, (15, 15), 0)
    _, thresh_rot = cv2.threshold(blur_rot, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours_rot, _ = cv2.findContours(
        thresh_rot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if contours_rot:
        largest_rot = max(contours_rot, key=cv2.contourArea)
        x, y, w_rot, h_rot = cv2.boundingRect(largest_rot)

        pad = 10
        x = max(0, x - pad)
        y = max(0, y - pad)
        w_rot = min(rotated_img.width - x, w_rot + 2 * pad)
        h_rot = min(rotated_img.height - y, h_rot + 2 * pad)

        rotated_img = rotated_img.crop((x, y, x + w_rot, y + h_rot))

    return rotated_img


def clean_for_cnn(img: Image.Image, target_size: tuple[int, int] = (224, 224)) -> Image.Image:
    return img.resize(target_size, Image.Resampling.BILINEAR)


def _order_points(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )


def _find_foil_quad(rgb: np.ndarray) -> np.ndarray | None:
    h, w = rgb.shape[:2]
    scale = 800 / max(h, w)
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
        if scale < 1 else rgb
    scale = small.shape[1] / w
    sh, sw = small.shape[:2]

    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (9, 9), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    close_k = np.ones((15, 15), np.uint8)

    best, best_area = None, 0.0
    for mask in (th, 255 - th):
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            frac = cv2.contourArea(c) / (sh * sw)
            if 0.10 < frac < 0.90 and frac > best_area:
                best, best_area = c, frac
    if best is None:
        return None

    hull = cv2.convexHull(best)
    approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
    if len(approx) == 4:
        quad = approx.reshape(4, 2).astype(np.float32)
    else:
        quad = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
    return _order_points(quad / scale)


def _warp_quad(rgb: np.ndarray, quad: np.ndarray) -> np.ndarray | None:
    tl, tr, br, bl = quad
    width = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    height = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
    if min(width, height) < MIN_CROP_SIDE:
        return None
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                   dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(rgb, M, (width, height), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def crop_foil(img: Image.Image) -> tuple[np.ndarray, bool]:
    """Skip foil detection and return the full image.

    Reason: our test images are phone photos of medicine packs where the pack
    fills most of the frame. Foil detection was finding background edges,
    hands, glare boundaries, and text-line separators — then warping to those,
    destroying the image. On our data, "no crop" is strictly better.

    If you need perspective correction for a specific use case, add a separate
    function and call it explicitly, don't have it fire by default.
    """
    rgb = np.asarray(img.convert("RGB"))
    return rgb, False
def upscale(rgb: np.ndarray, factor: float = UPSCALE, max_side: int = MAX_SIDE) -> np.ndarray:
    long_side = max(rgb.shape[:2])
    s = min(factor, max_side / long_side)
    if abs(s - 1.0) < 0.05:
        return rgb
    interp = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
    return cv2.resize(rgb, None, fx=s, fy=s, interpolation=interp)


def glare_fraction(rgb: np.ndarray) -> float:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    blown = (hsv[..., 2] >= 240) & (hsv[..., 1] < 40)
    return float(blown.mean())


def sharpness(rgb: np.ndarray, width: int = 1000) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    if w != width:
        gray = cv2.resize(gray, (width, max(1, int(h * width / w))),
                          interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def check_quality(img: Image.Image, max_glare: float = 0.08,
                  min_sharp: float = 60.0) -> dict:
    crop, found = crop_foil(img)
    g, sh = glare_fraction(crop), sharpness(crop)
    issues = []
    if g > max_glare:
        issues.append("glare")
    if sh < min_sharp:
        issues.append("blur")
    if not found:
        issues.append("no_strip_found")
    return {"ok": not [i for i in issues if i != "no_strip_found"],
            "issues": issues, "glare": g, "sharpness": sh, "crop_found": found}


def prepare_foil(img: Image.Image | list[Image.Image]) -> tuple[np.ndarray, dict]:
    frames = list(img) if isinstance(img, (list, tuple)) else [img]
    crops = [crop_foil(f) for f in frames]
    glare = [glare_fraction(c[0]) for c in crops]
    k = int(np.argmin(glare))
    rgb, found = crops[k]
    return upscale(rgb), {"crop_found": found, "glare": glare[k], "frame_index": k,
                          "sharpness": sharpness(rgb)}


def _flatten_illumination(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    small = cv2.resize(gray, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
    sigma = max(small.shape) / 10.0
    bg = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    flat = cv2.divide(gray, np.maximum(bg, 1), scale=255)

    lo, hi = np.percentile(flat, (1, 99.5))
    if hi - lo < 1:
        return flat
    return np.clip((flat.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


def _clahe_rgb(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)


def get_ocr_variants(rgb: np.ndarray) -> dict[str, np.ndarray]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return {"rgb": rgb, "flat": _flatten_illumination(gray), "clahe": _clahe_rgb(rgb)}


def get_hard_variants(flat: np.ndarray) -> dict[str, np.ndarray]:
    block = max(31, (max(flat.shape) // 40) | 1)
    adaptive = cv2.adaptiveThreshold(
        flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 10
    )
    return {"adaptive": adaptive, "adaptive_inv": 255 - adaptive}
