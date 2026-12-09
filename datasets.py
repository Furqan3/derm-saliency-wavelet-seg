"""Load image / ground truth pairs for ISBI2016 and PH2."""

import os
import glob


def load_isbi2016(root):
    """
    Expected layout (as unzipped from the ISIC archive):
        root/ISBI2016_ISIC_Part1_Training_Data/ISIC_0000000.jpg
        root/ISBI2016_ISIC_Part1_Training_GroundTruth/ISIC_0000000_Segmentation.png
    """
    img_dir = os.path.join(root, 'ISBI2016_ISIC_Part1_Training_Data')
    gt_dir = os.path.join(root, 'ISBI2016_ISIC_Part1_Training_GroundTruth')

    pairs = []
    for img_path in sorted(glob.glob(os.path.join(img_dir, '*.jpg'))):
        name = os.path.splitext(os.path.basename(img_path))[0]
        gt_path = os.path.join(gt_dir, name + '_Segmentation.png')
        if os.path.exists(gt_path):
            pairs.append((name, img_path, gt_path))
    return pairs


def load_ph2(root):
    """
    Expected layout (official PH2 download):
        root/PH2 Dataset images/IMD002/IMD002_Dermoscopic_Image/IMD002.bmp
        root/PH2 Dataset images/IMD002/IMD002_lesion/IMD002_lesion.bmp
    """
    pattern = os.path.join(root, '**', '*_Dermoscopic_Image', '*.bmp')

    pairs = []
    for img_path in sorted(glob.glob(pattern, recursive=True)):
        name = os.path.splitext(os.path.basename(img_path))[0]
        case_dir = os.path.dirname(os.path.dirname(img_path))
        gt_path = os.path.join(case_dir, name + '_lesion', name + '_lesion.bmp')
        if os.path.exists(gt_path):
            pairs.append((name, img_path, gt_path))
    return pairs


def load_dataset(name, root):
    if name == 'isbi2016':
        return load_isbi2016(root)
    if name == 'ph2':
        return load_ph2(root)
    raise ValueError('unknown dataset: ' + name)
