"""
Skin lesion segmentation using fusion saliency + wavelet based adaptive threshold.

Based on: Hu et al., "Automatic segmentation of dermoscopy images using saliency
combined with adaptive thresholding based on wavelet transform" (2020).

Pipeline:
    1. remove hair, the black frame and color charts (ISBI)
    2. color saliency map      (superpixels + sparse reconstruction error)
    3. brightness saliency map (blue channel compared with border patches)
    4. fusion = 0.32 * color + 0.68 * brightness
    5. wavelet based threshold (valley of the smoothed histogram)
    6. post processing (fill holes, closing, keep the central region)
"""

import warnings
import numpy as np
import cv2
import pywt
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.segmentation import slic
from skimage.filters import threshold_otsu
from sklearn.linear_model import Lasso
from sklearn.cluster import KMeans

warnings.filterwarnings('ignore')   # lasso convergence warnings are not important here


# parameters (same as the paper where possible)
ALPHA = 0.32          # weight of color saliency
BETA = 0.68           # weight of brightness saliency
PATCH_SIZE = 13       # W  (brightness saliency)
PATCH_STRIDE = 11     # tau1
LASSO_LAMBDA = 0.01   # sparsity in sparse coding
BNDCON_SIGMA = 10     # sigma for geodesic distance in boundary connectivity (Zhu et al.)
K2 = 8                # clusters for error propagation
TAU = 0.5             # weight in error propagation
SLIC_SCALES = [100, 200, 300]   # number of superpixels for multi-scale
HIST_SMOOTH_LEVEL = 2  # wavelet levels for smoothing the histogram (paper: two times)
WORK_SIZE = 512       # images are resized so the longer side is this size


# ---------------------------------------------------------------------------
# 1. Preprocessing
# ---------------------------------------------------------------------------

def resize_image(img, max_side=WORK_SIZE):
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return img
    new_size = (int(w * scale), int(h * scale))
    return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)


def remove_hair(img):
    """Simple DullRazor-like hair removal: black-hat to find hairs, then inpaint."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, hair_mask = cv2.threshold(blackhat, 12, 255, cv2.THRESH_BINARY)
    clean = cv2.inpaint(img, hair_mask, 3, cv2.INPAINT_TELEA)
    return clean


def remove_dark_frame(img):
    """
    Many ISBI images have a black circular frame (microscope vignette).
    It is darker than the lesion so it would look salient. Like the paper does
    for color charts, we replace these pixels with healthy skin color.
    Returns the new image and the mask of the frame.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    dark = (gray < 40).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    # keep only dark regions that touch the image border
    # (some images have a thin gray line at the edge, so look 5 px inside)
    labeled, n = ndimage.label(dark)
    m = 5
    border_labels = np.unique(np.concatenate([labeled[:m, :].ravel(), labeled[-m:, :].ravel(),
                                              labeled[:, :m].ravel(), labeled[:, -m:].ravel()]))
    frame = np.isin(labeled, border_labels[border_labels > 0])
    frame = cv2.dilate(frame.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0

    if frame.sum() < 0.01 * frame.size:       # no frame in this image
        return img, frame

    # healthy skin color = median of the brightest half of the remaining pixels
    inside = img[~frame]
    bright = inside[gray[~frame] > np.median(gray[~frame])]
    skin = np.median(bright, axis=0)

    out = img.copy()
    out[frame] = skin.astype(np.uint8)
    return out, frame


def fit_circle(xs, ys):
    """Least squares circle fit. Returns center, radius and mean error."""
    A = np.column_stack([xs, ys, np.ones(len(xs))])
    b = xs ** 2 + ys ** 2
    (a1, a2, a3), *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = a1 / 2, a2 / 2
    r = np.sqrt(a3 + cx ** 2 + cy ** 2)
    err = np.abs(np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2) - r).mean()
    return cx, cy, r, err


def remove_color_chart(img):
    """
    Some ISBI images have a color calibration chart: a colored disk cut by the
    image border. As in the paper (Basalamah et al.) we look for a partial circle
    and replace it with healthy skin color. Returns new image and the chart mask.
    1. candidate = blue / green or very saturated pixels (skin and lesions are
       red / brown and not so saturated) whose color is far from the typical
       skin color (median of the image border)
    2. keep regions that touch the border and are big enough
    3. keep only regions whose edge (inside the image) fits a circle well
    """
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float64) - [0, 128, 128]
    b = max(5, min(h, w) // 10)
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    skin = np.median(border, axis=0)
    dist = np.sqrt(((lab[:, :, 1:] - skin[1:]) ** 2).sum(axis=2))      # color only (a, b)
    blue_green = (lab[:, :, 1] < 0) | (lab[:, :, 2] < 0)
    chroma = np.sqrt(lab[:, :, 1] ** 2 + lab[:, :, 2] ** 2)
    very_colorful = chroma > 50                                        # e.g. orange charts
    cand = ((dist > 25) & (blue_green | very_colorful)).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    labeled, n = ndimage.label(cand)
    chart = np.zeros((h, w), bool)
    m = 5
    for i in range(1, n + 1):
        region = labeled == i
        if region.sum() < 0.005 * h * w:
            continue
        if not (region[:m].any() or region[-m:].any() or region[:, :m].any() or region[:, -m:].any()):
            continue

        # use the convex hull, so a ring shaped chart becomes a full disk
        cnt, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        hull = cv2.convexHull(max(cnt, key=len))
        disk = np.zeros((h, w), np.uint8)
        cv2.fillPoly(disk, [hull], 1)

        # edge points of the disk that are not on the image border
        cnt, _ = cv2.findContours(disk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pts = cnt[0][:, 0, :].astype(np.float64)
        inside = (pts[:, 0] > m) & (pts[:, 0] < w - 1 - m) & (pts[:, 1] > m) & (pts[:, 1] < h - 1 - m)
        pts = pts[inside]
        if len(pts) < 20:
            continue

        cx, cy, r, err = fit_circle(pts[:, 0], pts[:, 1])
        if err < 0.08 * r and 0.05 * max(h, w) < r < 0.6 * max(h, w):
            chart |= disk > 0

    if not chart.any():
        return img, chart

    chart = cv2.dilate(chart.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    rest = ~chart
    bright = img[rest][gray[rest] > np.median(gray[rest])]
    out = img.copy()
    out[chart] = np.median(bright, axis=0).astype(np.uint8)
    return out, chart


# ---------------------------------------------------------------------------
# 2. Color saliency (simplified version of Ahn et al.)
# ---------------------------------------------------------------------------

def superpixel_features(lab, labels):
    """Mean Lab color + mean position of every superpixel."""
    h, w = labels.shape
    n = labels.max() + 1
    ys, xs = np.mgrid[0:h, 0:w]
    feats = np.zeros((n, 5))
    for i in range(n):
        m = labels == i
        if m.sum() == 0:
            continue
        feats[i, 0:3] = lab[m].mean(axis=0)
        feats[i, 3] = xs[m].mean() / w
        feats[i, 4] = ys[m].mean() / h
    return feats


def boundary_connectivity(labels, lab_means):
    """
    Boundary connectivity of every superpixel (Zhu et al. 2014, ref. [46]):
        BndCon(p) = Len_bnd(p) / sqrt(Area(p))
    Area(p)    = sum over all superpixels q of exp(-d(p,q)^2 / (2 sigma^2))
    Len_bnd(p) = the same sum but only over superpixels on the image border
    d(p,q) is the geodesic distance: shortest path between p and q in the graph
    of neighbouring superpixels, where an edge costs the Lab color difference.
    Skin is connected to the border by similar colors -> high BndCon.
    """
    n = len(lab_means)

    # neighbouring superpixels (right and down neighbours of every pixel)
    pairs = np.concatenate([
        np.stack([labels[:, :-1].ravel(), labels[:, 1:].ravel()], axis=1),
        np.stack([labels[:-1, :].ravel(), labels[1:, :].ravel()], axis=1)])
    pairs = np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)

    cost = np.linalg.norm(lab_means[pairs[:, 0]] - lab_means[pairs[:, 1]], axis=1) + 1e-6
    graph = csr_matrix((cost, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    geo = dijkstra(graph, directed=False)

    sim = np.exp(-geo ** 2 / (2 * BNDCON_SIGMA ** 2))
    on_border = np.zeros(n, bool)
    on_border[np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))] = True

    area = sim.sum(axis=1)
    len_bnd = sim[:, on_border].sum(axis=1)
    return len_bnd / np.sqrt(area), on_border


def background_template(labels, lab_means):
    """
    Background template = superpixels on the image border, without the ones
    that belong to the lesion: we keep only superpixels with high boundary
    connectivity (background probability 1 - exp(-BndCon^2 / 2) > 0.5,
    as in Zhu et al.). A lesion touching the border has low BndCon.
    """
    bndcon, on_border = boundary_connectivity(labels, lab_means)
    bg_prob = 1 - np.exp(-bndcon ** 2 / 2)
    bg = np.where(on_border & (bg_prob > 0.5))[0]
    if len(bg) < 3:              # fallback: use every border superpixel
        bg = np.where(on_border)[0]
    return bg


def color_saliency_one_scale(img, lab, n_segments):
    labels = slic(img, n_segments=n_segments, compactness=10, start_label=0)
    feats = superpixel_features(lab, labels)
    bg_idx = background_template(labels, feats[:, 0:3])

    # scale features so color and position are on similar range
    feats[:, 0:3] = feats[:, 0:3] / 100.0
    D = feats[bg_idx]                                   # dictionary (n_bg x 5)

    # sparse coding: reconstruct each superpixel from the background
    lasso = Lasso(alpha=LASSO_LAMBDA, fit_intercept=False, max_iter=2000)
    lasso.fit(D.T, feats.T)
    recon = lasso.coef_ @ D                             # (n_sp x 5)
    error = np.sum((feats - recon) ** 2, axis=1)

    # context based error propagation (simplified):
    # mix each error with the mean error of similar colored superpixels
    km = KMeans(n_clusters=min(K2, len(feats)), n_init=5, random_state=0)
    groups = km.fit_predict(feats[:, 0:3])
    smooth = error.copy()
    for g in np.unique(groups):
        smooth[groups == g] = TAU * error[groups == g] + (1 - TAU) * error[groups == g].mean()

    return smooth[labels]                               # back to pixel level


def color_saliency(img):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float64)
    lab[:, :, 0] = lab[:, :, 0] * 100 / 255           # L to 0..100
    lab[:, :, 1:] = lab[:, :, 1:] - 128               # a, b to -128..127

    maps = [color_saliency_one_scale(img, lab, n) for n in SLIC_SCALES]
    sal = np.mean(maps, axis=0)
    return normalize(sal)


# ---------------------------------------------------------------------------
# 3. Brightness saliency (Fan et al.)
# ---------------------------------------------------------------------------

def border_patch_means(channel, size=PATCH_SIZE, stride=PATCH_STRIDE):
    h, w = channel.shape
    means = []
    for x in range(0, w - size + 1, stride):           # top and bottom
        means.append(channel[0:size, x:x + size].mean())
        means.append(channel[h - size:h, x:x + size].mean())
    for y in range(0, h - size + 1, stride):           # left and right
        means.append(channel[y:y + size, 0:size].mean())
        means.append(channel[y:y + size, w - size:w].mean())
    return np.array(means)


def brightness_saliency(img):
    blue = img[:, :, 2].astype(np.float64)             # image is RGB
    m = border_patch_means(blue)
    weights = m / m.sum()                              # eq. (1)

    sal = np.zeros_like(blue)
    for mi, wi in zip(m, weights):
        sal += wi * np.maximum(mi - blue, 0)           # eq. (2) and (3)
    return normalize(sal)


# ---------------------------------------------------------------------------
# 4. Fusion
# ---------------------------------------------------------------------------

def fusion_saliency(color_sal, bright_sal):
    return normalize(ALPHA * color_sal + BETA * bright_sal)   # eq. (4)


# ---------------------------------------------------------------------------
# 5. Adaptive threshold based on wavelet transform
# ---------------------------------------------------------------------------

def wavelet_threshold(sal_map, ignore=None):
    """
    1. 2-level wavelet (bior1.1) on the saliency map -> approximation image
    2. histogram of the approximation image
    3. smooth the histogram with wavelet (bior6.8), keep only approximation
    4. threshold = deepest valley of the smooth histogram
    ignore: optional mask of pixels to leave out of the histogram (black frame)
    """
    approx = pywt.wavedec2(sal_map, 'bior1.1', level=2)[0]
    approx = approx / 4.0          # haar approximation grows x2 per level

    values = approx.ravel()
    if ignore is not None and ignore.any():
        small = cv2.resize(ignore.astype(np.uint8), (approx.shape[1], approx.shape[0]),
                           interpolation=cv2.INTER_NEAREST)
        values = approx[small == 0]

    hist, edges = np.histogram(values, bins=256, range=(0, 1))
    hist = hist.astype(np.float64)

    coeffs = pywt.wavedec(hist, 'bior6.8', level=HIST_SMOOTH_LEVEL)
    for i in range(1, len(coeffs)):
        coeffs[i] = np.zeros_like(coeffs[i])           # drop the details
    smooth = pywt.waverec(coeffs, 'bior6.8')[:len(hist)]

    # find the deepest valley of the smooth histogram. depth of a valley =
    # (lower of the two highest points on its left and right) - (valley height).
    # this is the point that best separates the two modes (skin and lesion).
    valley = None
    best_depth = -1
    for i in range(1, len(smooth) - 1):
        if smooth[i] <= smooth[i - 1] and smooth[i] < smooth[i + 1]:
            depth = min(smooth[:i].max(), smooth[i + 1:].max()) - smooth[i]
            if depth > best_depth:
                best_depth = depth
                valley = i

    if valley is None:                                  # histogram not bimodal
        return threshold_otsu(values)
    return (edges[valley] + edges[valley + 1]) / 2


# ---------------------------------------------------------------------------
# 6. Post processing
# ---------------------------------------------------------------------------

def postprocess(mask):
    mask = ndimage.binary_fill_holes(mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    mask = ndimage.binary_fill_holes(mask)

    labeled, n = ndimage.label(mask)
    if n <= 1:
        return mask.astype(np.uint8)

    # gaussian mask: regions near the image center get higher weight, eq. (8)
    # GM = exp(-1/theta * ((x - xc)^2 / r + (y - yc)^2 / c)),  theta = 0.01 L
    r, c = mask.shape
    xs, ys = np.mgrid[0:r, 0:c]          # x = row, y = column
    theta = 0.01 * max(r, c)             # L = length of the longer side
    gm = np.exp(-((xs - r / 2) ** 2 / r + (ys - c / 2) ** 2 / c) / theta)

    scores = ndimage.sum(gm, labeled, index=range(1, n + 1))
    best = np.argmax(scores) + 1
    return (labeled == best).astype(np.uint8)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def normalize(x):
    x = x.astype(np.float64)
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


def segment(img_rgb, return_steps=False):
    """Full pipeline. Input: RGB uint8 image. Output: binary mask (same size)."""
    h, w = img_rgb.shape[:2]

    img = resize_image(img_rgb)
    img = remove_hair(img)
    img, frame = remove_dark_frame(img)
    img, chart = remove_color_chart(img)
    frame = frame | chart              # pixels that are not skin or lesion

    c_sal = color_saliency(img)
    b_sal = brightness_saliency(img)
    f_sal = fusion_saliency(c_sal, b_sal)

    t = wavelet_threshold(f_sal, ignore=frame)
    mask = (f_sal >= t) & ~frame
    mask = postprocess(mask)

    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    if return_steps:
        return mask, {'clean': img, 'color': c_sal, 'brightness': b_sal,
                      'fusion': f_sal, 'threshold': t}
    return mask
