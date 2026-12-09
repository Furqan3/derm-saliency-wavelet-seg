"""
The official PH2 links (fc.up.pt / dropbox) are dead, so we use copies from
Hugging Face and convert them to the normal PH2 folder layout:

    data/PH2Dataset/PH2 Dataset images/IMD002/IMD002_Dermoscopic_Image/IMD002.bmp
    data/PH2Dataset/PH2 Dataset images/IMD002/IMD002_lesion/IMD002_lesion.bmp

Sources:
    images (original size): huggingface.co/datasets/Shah1st/PH2
    masks  (256 x 256)    : huggingface.co/datasets/ahishamm/ph2_masks

The masks are only 256x256, so we resize them back to the image size
(bilinear + threshold at 0.5 to get smooth borders).

Usage:
    python prepare_ph2.py --src data/ph2_hf --dst data/PH2Dataset
"""

import os
import io
import argparse

import numpy as np
import cv2
import pyarrow.parquet as pq
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', default='data/ph2_hf')
    parser.add_argument('--dst', default='data/PH2Dataset')
    args = parser.parse_args()

    images = pq.read_table(os.path.join(args.src, 'images.parquet')).to_pylist()
    masks = pq.read_table(os.path.join(args.src, 'masks.parquet')).to_pylist()

    # masks by name, e.g. 'IMD002'
    mask_of = {}
    for row in masks:
        name = os.path.splitext(row['label']['path'])[0]
        mask_of[name] = row['label']['bytes']

    count = 0
    for row in images:
        name = os.path.splitext(row['filename'])[0]
        if name not in mask_of:
            print('no mask for', name)
            continue

        img = Image.open(io.BytesIO(row['image']['bytes'])).convert('RGB')
        img = np.array(img)
        h, w = img.shape[:2]

        mask = np.array(Image.open(io.BytesIO(mask_of[name])).convert('L'), dtype=np.float32)
        mask = mask / mask.max()
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = (mask >= 0.5).astype(np.uint8) * 255

        case_dir = os.path.join(args.dst, 'PH2 Dataset images', name)
        img_dir = os.path.join(case_dir, name + '_Dermoscopic_Image')
        mask_dir = os.path.join(case_dir, name + '_lesion')
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)

        cv2.imwrite(os.path.join(img_dir, name + '.bmp'), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(mask_dir, name + '_lesion.bmp'), mask)
        count += 1

    print('saved %d PH2 cases to %s' % (count, args.dst))


if __name__ == '__main__':
    main()
