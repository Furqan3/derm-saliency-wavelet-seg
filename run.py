"""
Run the segmentation on a whole dataset and evaluate it.

Examples:
    python run.py --dataset isbi2016 --data_dir data/isbi2016
    python run.py --dataset ph2      --data_dir data/PH2Dataset
    python run.py --dataset isbi2016 --data_dir data/isbi2016 --limit 20
"""

import os
import csv
import argparse
from multiprocessing import Pool

import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from segmentation import segment
from datasets import load_dataset
from metrics import compute_metrics


def save_figure(path, img, steps, mask, gt):
    fig, ax = plt.subplots(1, 5, figsize=(20, 4))
    ax[0].imshow(img)
    ax[0].set_title('input')
    ax[1].imshow(steps['color'], cmap='gray')
    ax[1].set_title('color saliency')
    ax[2].imshow(steps['brightness'], cmap='gray')
    ax[2].set_title('brightness saliency')
    ax[3].imshow(steps['fusion'], cmap='gray')
    ax[3].set_title('fusion (t = %.2f)' % steps['threshold'])

    # green = ground truth, red = our result (same as in the paper)
    overlay = img.copy()
    gt_cnt, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pr_cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    thick = max(2, img.shape[1] // 250)
    cv2.drawContours(overlay, gt_cnt, -1, (0, 255, 0), thick)
    cv2.drawContours(overlay, pr_cnt, -1, (255, 0, 0), thick)
    ax[4].imshow(overlay)
    ax[4].set_title('result (green=GT, red=ours)')

    for a in ax:
        a.axis('off')
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close(fig)


def process_one(args):
    name, img_path, gt_path, out_dir, save_fig = args

    img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE) > 127

    mask, steps = segment(img, return_steps=True)
    cv2.imwrite(os.path.join(out_dir, 'masks', name + '.png'), mask * 255)

    if save_fig:
        small = 600 / max(img.shape[:2])
        size = (int(img.shape[1] * small), int(img.shape[0] * small))
        save_figure(os.path.join(out_dir, 'figures', name + '.png'),
                    cv2.resize(img, size),
                    steps,
                    cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST),
                    cv2.resize(gt.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST))

    scores = compute_metrics(mask, gt)
    scores['name'] = name
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, choices=['isbi2016', 'ph2'])
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--out_dir', default='results')
    parser.add_argument('--limit', type=int, default=0, help='only use first N images')
    parser.add_argument('--figures', type=int, default=20, help='save step figures for first N images')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()

    pairs = load_dataset(args.dataset, args.data_dir)
    if args.limit > 0:
        pairs = pairs[:args.limit]
    print('found %d images in %s' % (len(pairs), args.data_dir))
    if len(pairs) == 0:
        return

    out_dir = os.path.join(args.out_dir, args.dataset)
    os.makedirs(os.path.join(out_dir, 'masks'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'figures'), exist_ok=True)

    jobs = [(name, img, gt, out_dir, i < args.figures)
            for i, (name, img, gt) in enumerate(pairs)]

    results = []
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap(process_one, jobs)):
            results.append(r)
            print('[%d/%d] %s  DSC = %.2f' % (i + 1, len(jobs), r['name'], r['dsc']))

    # save per image scores
    keys = ['precision', 'recall', 'error', 'dsc', 'hm', 'xor']
    with open(os.path.join(out_dir, 'metrics.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['name'] + keys)
        for r in results:
            writer.writerow([r['name']] + ['%.2f' % r[k] for k in keys])

    # average scores (like table 3 / table 4 in the paper)
    print('\nAverage results on %s (%d images)' % (args.dataset, len(results)))
    lines = []
    for k in keys:
        lines.append('%-10s %.2f' % (k, np.mean([r[k] for r in results])))
    print('\n'.join(lines))
    with open(os.path.join(out_dir, 'summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
