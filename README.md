# Skin lesion segmentation: fusion saliency + wavelet threshold

Implementation of *Hu et al. (2020), "Automatic segmentation of dermoscopy images
using saliency combined with adaptive thresholding based on wavelet transform"*.
Unsupervised, no training needed. Works on ISBI2016 and PH2.

## Files
| file | what it does |
|---|---|
| `segmentation.py` | the whole method (one function per step) |
| `datasets.py` | finds image / ground-truth pairs for ISBI2016 and PH2 |
| `metrics.py` | Precision, Recall, Error, DSC, HM, XOR (eq. 9-14) |
| `run.py` | runs a dataset, saves masks, figures and scores |
| `prepare_ph2.py` | converts the Hugging Face PH2 copy into the normal PH2 folder layout |
| `skin_lesion_segmentation.ipynb` | **everything in one notebook, already run**: method, results on both datasets, the paper's experiments (Tables 1-4, Fig. 2) and figures |

## Pipeline
1. resize (longer side 512) -> hair removal (black-hat + inpaint) -> replace black frame with skin color
2. **color saliency**: SLIC superpixels (3 scales), background template by boundary connectivity (k-means K1=4), sparse reconstruction error (Lasso, lambda=0.01), simple error propagation (K2=8, tau=0.5)
3. **brightness saliency**: blue channel vs. 13x13 border patches (stride 11), weighted by patch brightness
4. **fusion** = 0.32 * color + 0.68 * brightness
5. **wavelet threshold**: 2-level bior1.1 approximation -> histogram -> smooth with 5-level bior6.8 -> threshold at the deepest valley
6. **post-processing**: fill holes, closing, keep the connected region closest to the center (Gaussian weight)

## Run
```bash
pip install -r requirements.txt

# ISBI2016 (already downloaded into data/isbi2016)
python run.py --dataset isbi2016 --data_dir data/isbi2016 --workers 8

# PH2 (put the unzipped PH2Dataset folder in data/)
python run.py --dataset ph2 --data_dir data/PH2Dataset --workers 8

# quick test on a few images
python run.py --dataset isbi2016 --data_dir data/isbi2016 --limit 20
```
Outputs go to `results/<dataset>/`: `masks/`, `figures/` (step-by-step images
for the first 20, green = ground truth, red = ours), `metrics.csv`, `summary.txt`.

## Datasets
- **ISBI2016** training set (900 images):
  `https://isic-archive.s3.amazonaws.com/challenges/2016/ISBI2016_ISIC_Part1_Training_Data.zip`
  and `..._Training_GroundTruth.zip`
- **PH2** (200 images): the official links (fc.up.pt, dropbox) are dead. We use
  Hugging Face copies: images from `Shah1st/PH2` (original size) and masks from
  `ahishamm/ph2_masks` (256x256, resized back to image size). Put the two parquet
  files in `data/ph2_hf/` as `images.parquet` and `masks.parquet`, then run
  `python prepare_ph2.py`. This creates
  `data/PH2Dataset/PH2 Dataset images/IMD002/IMD002_Dermoscopic_Image/IMD002.bmp` etc.
  (an official PH2 download with the same layout also works directly).

## Results
| dataset | | Precision | Recall | Error | DSC | HM | XOR |
|---|---|---|---|---|---|---|---|
| PH2 (200) | ours | 93.31 | 86.60 | 8.13 | 87.57 | 19.04 | 24.24 |
| | paper | 91.34 | 94.24 | 5.34 | 92.19 | 13.86 | 15.87 |
| ISBI2016 (900) | ours | 94.50 | 74.81 | 9.00 | 80.80 | 27.62 | 46.40 |
| | paper | 96.41 | 76.62 | 8.11 | 82.39 | 26.18 | 31.44 |

Median DSC: PH2 93.5, ISBI2016 88.9. Failures (DSC < 30): 8 on PH2, 54 on ISBI2016.
The saliency maps are good (choosing the best threshold per image by hand would
give DSC 94.6 / 91.5), so most of the remaining error comes from the threshold
choice. ISBI failures are mostly images with color calibration charts (the paper
removes them with circle detection, not done here) and very low contrast lesions.
PH2 masks are upscaled from 256x256, which costs a little accuracy at the borders.

## Differences from the paper

| Component | Our code | Hu et al. (2020) | Match |
|---|---|---|---|
| Hair removal | Black-hat filter + inpainting | Lee et al. (DullRazor) | Different |
| Image resizing | Longer side resized to 512 px | Not specified | Added |
| Dark frame removal | Black microscope border replaced with skin color, left out of the threshold histogram | Not used | Added |
| Color chart removal (ISBI) | Not done | Circle detection, chart replaced with skin pixels | Missing |
| Superpixel features | Mean CIELAB color + mean (x, y) position | Color and spatial cues (Ahn et al.) | Aligned |
| Superpixels | SLIC, 100 / 200 / 300 (our choice, not given in the paper) | Multi-scale superpixels | Aligned |
| Background template | K-means (K1 = 4) on superpixel colors, boundary connectivity per color cluster | K-means (K1 = 4), boundary connectivity per superpixel | Modified |
| Sparse reconstruction | Lasso, λ = 0.01 | Sparse coding, λ = 0.01 | Matches |
| Error propagation | Mix each error with its K-means cluster mean (K2 = 8, τ = 0.5) | Context-based error propagation (K2 = 8, τ = 0.5) | Simplified |
| Brightness saliency | Blue channel, Eqs. 1–3 | Blue channel, Eqs. 1–3 | Matches |
| Boundary patches | 13 × 13, stride 11 | W = 13, τ1 = 11 | Matches |
| Saliency fusion | 0.32 × color + 0.68 × brightness | α = 0.32, β = 0.68 | Exact |
| Wavelet approximation | bior1.1, 2 levels | bior1.1, two decompositions | Matches |
| Histogram smoothing | bior6.8, 5 levels, 256 bins (with 2 levels, DSC dropped to about 78) | bior6.8, two decompositions, bins not given | Different |
| Threshold selection | Deepest valley of the smoothed histogram, Otsu if no valley | Global local minimum of the smoothed PDF (method not detailed) | Interpretation |
| Hole filling | Yes | Yes | Matches |
| Morphological closing | Yes (7 × 7 ellipse) | Yes (size not given) | Matches |
| Gaussian center weighting | Normalized coordinates, θ = 0.1 (θ values not directly comparable) | Pixel coordinates, θ = 0.01L | Different |
| Region selection | Region with the largest Gaussian-weighted area | Largest area after multiplying by the Gaussian mask | Matches |
| Evaluation metrics | Precision, Recall, Error, DSC, XOR, HM (Eqs. 9–14) | Same | Matches |
| PH2 ground truth | 256 × 256 masks (Hugging Face copy) scaled up to image size | Original full-resolution masks | Different |
