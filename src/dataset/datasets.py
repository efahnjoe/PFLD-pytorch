import numpy as np
import cv2
import torch
from torch.utils import data
from torch.utils.data import DataLoader
import sys
import os

sys.path.append("..")


# ---------------------------------------------------------------------------
# Geometric Augmentations (update both image AND landmarks)
# ---------------------------------------------------------------------------


def flip(img, annotation):
    """Horizontal flip. x' = 1 - x"""
    img = np.fliplr(img).copy()
    new_annotation = annotation.copy()
    new_annotation[0::2] = 1.0 - annotation[0::2]
    return img, new_annotation


def rotate(img, annotation, max_angle=30):
    """Rotate around image center. Denormalize -> rotate -> renormalize."""
    angle = np.random.uniform(-max_angle, max_angle)
    h, w = img.shape[:2]
    rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)

    img_rotated = cv2.warpAffine(
        img,
        rot_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    lx = annotation[0::2].copy() * w
    ly = annotation[1::2].copy() * h
    new_lx = rot_mat[0][0] * lx + rot_mat[0][1] * ly + rot_mat[0][2]
    new_ly = rot_mat[1][0] * lx + rot_mat[1][1] * ly + rot_mat[1][2]

    new_annotation = np.zeros_like(annotation)
    new_annotation[0::2] = new_lx / w
    new_annotation[1::2] = new_ly / h
    return img_rotated, new_annotation


def random_crop(img, annotation, margin_ratio=(0.05, 0.25)):
    """
    Randomly crop around the face with variable margin.

    Args:
        img: Input image (H, W, 3)
        annotation: Landmarks in normalized coordinates [0, 1]
        margin_ratio: (low, high) range for margin sampling relative to face size
    """
    h, w = img.shape[:2]
    lx = annotation[0::2]
    ly = annotation[1::2]

    face_x1, face_x2 = lx.min(), lx.max()
    face_y1, face_y2 = ly.min(), ly.max()
    face_w = face_x2 - face_x1
    face_h = face_y2 - face_y1

    # Sample margin ratio and expand crop boundaries
    low, high = margin_ratio
    crop_x1 = max(0.0, face_x1 - np.random.uniform(low, high) * face_w)
    crop_x2 = min(1.0, face_x2 + np.random.uniform(low, high) * face_w)
    crop_y1 = max(0.0, face_y1 - np.random.uniform(low, high) * face_h)
    crop_y2 = min(1.0, face_y2 + np.random.uniform(low, high) * face_h)

    # Skip if crop is too small
    if (crop_x2 - crop_x1) < 0.1 or (crop_y2 - crop_y1) < 0.1:
        return img, annotation

    px1, px2 = int(crop_x1 * w), int(crop_x2 * w)
    py1, py2 = int(crop_y1 * h), int(crop_y2 * h)
    px2, py2 = max(px2, px1 + 1), max(py2, py1 + 1)

    img_cropped = img[py1:py2, px1:px2]

    # Renormalize landmarks to cropped coordinate system
    new_annotation = annotation.copy()
    new_annotation[0::2] = (lx - crop_x1) / (crop_x2 - crop_x1)
    new_annotation[1::2] = (ly - crop_y1) / (crop_y2 - crop_y1)
    return img_cropped, new_annotation


def random_perspective(img, annotation, distortion=0.05):
    """
    Mild perspective transform to simulate camera angle variation.

    Args:
        distortion: Max distortion as fraction of image dimension
    """
    h, w = img.shape[:2]
    d = distortion
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + np.float32(
        [
            [np.random.uniform(-d, d) * w, np.random.uniform(-d, d) * h],
            [np.random.uniform(-d, d) * w, np.random.uniform(-d, d) * h],
            [np.random.uniform(-d, d) * w, np.random.uniform(-d, d) * h],
            [np.random.uniform(-d, d) * w, np.random.uniform(-d, d) * h],
        ]
    )

    M = cv2.getPerspectiveTransform(src, dst)
    img_warped = cv2.warpPerspective(
        img,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    lx = annotation[0::2].copy() * w
    ly = annotation[1::2].copy() * h
    ones = np.ones_like(lx)
    pts = np.stack([lx, ly, ones], axis=0)  # [3, N]
    new_pts = M @ pts  # [3, N]
    new_lx = new_pts[0] / (new_pts[2] + 1e-8)
    new_ly = new_pts[1] / (new_pts[2] + 1e-8)

    new_annotation = annotation.copy()
    new_annotation[0::2] = new_lx / w
    new_annotation[1::2] = new_ly / h
    return img_warped, new_annotation


# ---------------------------------------------------------------------------
# Appearance Augmentations (image only, landmarks unchanged)
# ---------------------------------------------------------------------------


def random_brightness(img, brightness=0.4):
    """Random brightness adjustment."""
    alpha = 1.0 + np.random.uniform(-brightness, brightness)
    return np.clip(img.astype(np.float32) * alpha, 0, 255).astype(np.uint8)


def random_contrast(img, contrast=0.4):
    """Random contrast adjustment using luminance-preserving blend."""
    coef = np.array([[[0.114, 0.587, 0.299]]])
    alpha = 1.0 + np.random.uniform(-contrast, contrast)
    gray = np.sum(img.astype(np.float32) * coef, axis=2, keepdims=True)
    img = img.astype(np.float32) * alpha + gray * (1.0 - alpha)
    return np.clip(img, 0, 255).astype(np.uint8)


def random_saturation(img, saturation=0.4):
    """Random saturation adjustment."""
    coef = np.array([[[0.299, 0.587, 0.114]]])
    alpha = 1.0 + np.random.uniform(-saturation, saturation)
    gray = np.sum(img.astype(np.float32) * coef, axis=2, keepdims=True)
    img = img.astype(np.float32) * alpha + gray * (1.0 - alpha)
    return np.clip(img, 0, 255).astype(np.uint8)


def random_hue(img, hue=0.1):
    """Random hue shift in HSV space."""
    shift = int(np.random.uniform(-hue, hue) * 180)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int32)
    hsv[:, :, 0] = (hsv[:, :, 0] + shift) % 180
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def random_grayscale(img):
    """Convert to grayscale and back to remove color cues."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def gaussian_blur(img, max_ksize=5):
    """Gaussian blur to simulate out-of-focus or low-resolution input."""
    ksize = np.random.choice([3, 5] if max_ksize >= 5 else [3])
    return cv2.GaussianBlur(img, (ksize, ksize), sigmaX=0)


def random_noise(img, std_ratio=0.05):
    """Additive Gaussian noise."""
    std = np.random.uniform(0, std_ratio) * 255
    noise = np.random.randn(*img.shape).astype(np.float32) * std
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def channel_shuffle(img):
    """Shuffle RGB channels to break color-order dependency."""
    ch = [0, 1, 2]
    np.random.shuffle(ch)
    return img[..., ch]


def cutout(img, annotation, num_holes=3, max_h=0.15, max_w=0.15):
    """
    Random rectangular occlusion to simulate partial face occlusion.

    Landmarks are NOT removed — the model must infer occluded points
    from surrounding context.

    Args:
        num_holes: Number of rectangular holes
        max_h, max_w: Maximum hole size as fraction of image dimension
    """
    h, w = img.shape[:2]
    img = img.copy()
    for _ in range(num_holes):
        hole_h = int(np.random.uniform(0.02, max_h) * h)
        hole_w = int(np.random.uniform(0.02, max_w) * w)
        cy = np.random.randint(0, h)
        cx = np.random.randint(0, w)
        y1, y2 = max(0, cy - hole_h // 2), min(h, cy + hole_h // 2)
        x1, x2 = max(0, cx - hole_w // 2), min(w, cx + hole_w // 2)
        img[y1:y2, x1:x2] = 0
    return img, annotation


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class WLFWDatasets(data.Dataset):
    """WFLW dataset with augmentations for facial landmark detection."""

    def __init__(self, file_list, input_size=192, is_train=True):
        """
        Args:
            file_list: Path to file containing image paths and annotations
            input_size: Output image size (both width and height)
            is_train: Whether in training mode (applies augmentations)
        """
        self.input_size = input_size
        self.is_train = is_train

        with open(file_list, "r") as f:
            self.lines = f.readlines()

        if len(self.lines) == 0:
            raise ValueError(f"No data found in {file_list}")

    def __getitem__(self, index):
        line = self.lines[index].strip().split()
        img_path = line[0]

        # Parse: img_path(1) + landmarks(196) + attributes(6) + euler(3) = 206 cols
        try:
            landmark = np.asarray(line[1:197], dtype=np.float32)
            attribute = np.asarray(line[197:203], dtype=np.int32)
            euler_angle = np.asarray(line[203:206], dtype=np.float32)
        except (IndexError, ValueError):
            return self.__getitem__((index + 1) % len(self.lines))

        img = cv2.imread(img_path)
        if img is None:
            return self.__getitem__((index + 1) % len(self.lines))

        annotation = landmark.copy()

        if self.is_train:
            # Geometric augmentations (image + landmark)
            # Order: crop -> rotate -> perspective -> flip

            if np.random.random() < 0.6:
                img, annotation = random_crop(
                    img, annotation, margin_ratio=(0.05, 0.20)
                )

            if np.random.random() < 0.7:
                img, annotation = rotate(img, annotation, max_angle=20)

            if np.random.random() < 0.15:
                img, annotation = random_perspective(img, annotation, distortion=0.03)

            if np.random.random() < 0.5:
                img, annotation = flip(img, annotation)

            # Appearance augmentations (image only)
            if np.random.random() < 0.6:
                img = random_brightness(img, brightness=0.4)
            if np.random.random() < 0.6:
                img = random_contrast(img, contrast=0.4)
            if np.random.random() < 0.5:
                img = random_saturation(img, saturation=0.4)
            if np.random.random() < 0.4:
                img = random_hue(img, hue=0.1)
            if np.random.random() < 0.1:
                img = random_grayscale(img)
            if np.random.random() < 0.2:
                img = gaussian_blur(img)
            if np.random.random() < 0.3:
                img = random_noise(img, std_ratio=0.04)
            if np.random.random() < 0.2:
                img = channel_shuffle(img)

            # Occlusion augmentation (after geometric transforms)
            if np.random.random() < 0.3:
                img, annotation = cutout(
                    img, annotation, num_holes=2, max_h=0.15, max_w=0.15
                )

        # Resize and normalize
        img = cv2.resize(
            img, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR
        )

        trans_landmark = np.clip(annotation, 0.0, 1.0)

        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5  # Normalize to [-1, 1]
        img = img.transpose((2, 0, 1))  # HWC -> CHW

        return (
            torch.from_numpy(img),
            torch.from_numpy(trans_landmark),
            torch.from_numpy(attribute),
            torch.from_numpy(euler_angle),
        )

    def __len__(self):
        return len(self.lines)


if __name__ == "__main__":
    file_list = "./output/train_data/list.txt"
    if not os.path.exists(file_list):
        print(f"Test file {file_list} not found.")
    else:
        dataset = WLFWDatasets(file_list, input_size=192, is_train=True)
        loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
        for i, (img, lm, attr, euler) in enumerate(loader):
            print(
                f"Batch {i}: img={img.shape}, lm={lm.shape}, "
                f"lm_range=[{lm.min():.3f}, {lm.max():.3f}]"
            )
            if i >= 2:
                break
