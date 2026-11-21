"""Transformer and ViT encoders with CTC decoding for short signatures."""
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn

from ctc import beam_decode

ROOT = Path(__file__).resolve().parent
HEIGHT, WIDTH, STRIDE = 40, 176, 4
CKPT = ROOT / 'weights' / 'signature.pt'
CHECKPOINTS = {'transformer': CKPT, 'transformer-robust': ROOT / 'weights' / 'transformer-robust.pt',
               'vit': ROOT / 'weights' / 'vit.pt', 'vit-dense': ROOT / 'weights' / 'vit-dense.pt'}
MODEL_LABELS = {'transformer': 'CNN + Transformer + CTC', 'local': 'CNN–MLP + CTC', 'vit': 'ViT + CTC',
                'vit-dense': 'ViT（步幅 4） + CTC', 'transformer-robust': 'CNN + Transformer（困难样本） + CTC'}


def fit_ink(ink):
    """Place cropped bright strokes on a dark fixed-size input, aspect ratio intact."""
    rows, columns = np.where(ink > 36)
    if len(rows) < 12 or np.ptp(rows) < 2 or np.ptp(columns) < 2:
        raise ValueError('图像中没有足够的笔迹，请检查裁切或重新书写。')
    ink = ink[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    height, width = ink.shape
    scale = min(32 / height, (WIDTH - 12) / width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    ink = cv2.resize(ink, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    packed = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    top = (HEIGHT - size[1]) // 2
    packed[top:top + size[1], 6:6 + size[0]] = ink
    return packed


def preprocess(image):
    image = ImageOps.exif_transpose(image).convert('RGBA')
    image.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
    paper = Image.new('RGBA', image.size, 'white')
    gray = np.asarray(Image.alpha_composite(paper, image).convert('L'))
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    if np.median(border) < 110:
        gray = 255 - gray
    # Estimate slow illumination changes without widening the original strokes.
    radius = max(5, min(45, min(gray.shape) // 18)) | 1
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius, radius)))
    dark = cv2.subtract(background, gray)
    contrast = int(dark.max())
    if contrast < 25:
        raise ValueError('图像笔迹太淡，请使用深色笔迹和浅色背景。')
    ink = np.clip((dark.astype(np.float32) - 12) * (255 / max(36, contrast - 12)), 0, 255).astype('uint8')
    # Filter isolated specks before finding the handwriting bounds.
    count, labels, stats, _ = cv2.connectedComponentsWithStats((ink > 33).astype('uint8'))
    if count > 1:
        area_limit = max(3, int(stats[1:, cv2.CC_STAT_AREA].max() * .017))
        tiny = np.flatnonzero((stats[:, cv2.CC_STAT_AREA] < area_limit) & (np.arange(count) != 0))
        ink[np.isin(labels, tiny)] = 0
    return fit_ink(ink)


class SignatureNet(nn.Module):
    time_stride = STRIDE

    def __init__(self, classes, variant='transformer'):
        super().__init__()
        channels = (1, 24, 48, 64)
        self.features = nn.Sequential(*(layer for index, step in enumerate(((2, 2), (2, 2), (2, 1)))
                                        for layer in (nn.Conv2d(channels[index], channels[index + 1], 3, step, 1, bias=False),
                                                      nn.BatchNorm2d(channels[index + 1]), nn.GELU())))
        self.project = nn.Linear(64 * 5, 96)
        self.position = nn.Parameter(torch.empty(1, WIDTH // STRIDE, 96))
        nn.init.trunc_normal_(self.position, std=.02)
        if variant == 'transformer':
            layer = nn.TransformerEncoderLayer(96, 4, 192, .1, activation='gelu',
                                               batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        elif variant == 'local':
            self.encoder = nn.Sequential(ResidualMLP(), ResidualMLP())
        else:
            raise ValueError(f'Unknown variant: {variant}')
        self.output = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, classes + 1))

    def forward(self, image):
        columns = self.features(image).permute(0, 3, 1, 2).flatten(2)
        return self.output(self.encoder(self.project(columns) + self.position))


class ResidualMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 384), nn.GELU(),
                                   nn.Dropout(.1), nn.Linear(384, 96), nn.Dropout(.1))

    def forward(self, tokens):
        return tokens + self.block(tokens)


class VisionTransformer(nn.Module):
    patch_size = 8

    def __init__(self, classes, time_stride=8):
        super().__init__()
        self.time_stride = time_stride
        self.rows = HEIGHT // self.patch_size
        self.columns = WIDTH // time_stride
        padding = (self.patch_size - time_stride) // 2
        self.patch_projection = nn.Conv2d(1, 96, self.patch_size, stride=(self.patch_size, time_stride),
                                          padding=(0, padding))
        self.position = nn.Parameter(torch.empty(1, self.rows * self.columns, 96))
        nn.init.trunc_normal_(self.position, std=.02)
        layer = nn.TransformerEncoderLayer(96, 4, 192, .1, activation='gelu',
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, classes + 1))

    def forward(self, image):
        patches = self.patch_projection(image).flatten(2).transpose(1, 2)
        encoded = self.encoder(patches + self.position)
        # Collapse the vertical patch axis and preserve horizontal order for CTC.
        columns = encoded.reshape(image.shape[0], self.rows, self.columns, -1).mean(dim=1)
        return self.output(columns)


def build_model(classes, variant):
    if variant == 'vit':
        return VisionTransformer(classes)
    if variant == 'vit-dense':
        return VisionTransformer(classes, time_stride=STRIDE)
    if variant == 'transformer-robust':
        return SignatureNet(classes)
    return SignatureNet(classes, variant)


def decode(path, alphabet):
    # Merge neighboring repeats before removing blank, so A, blank, A stays AA.
    return ''.join(alphabet[value - 1] for index, value in enumerate(path)
                   if value and (index == 0 or value != path[index - 1]))


def edit_distance(source, target):
    row = list(range(len(target) + 1))
    for i, source_char in enumerate(source, 1):
        next_row = [i]
        for j, target_char in enumerate(target, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (source_char != target_char)))
        row = next_row
    return row[-1]


class Predictor:
    def __init__(self, checkpoint=CKPT, decoder='greedy'):
        torch.set_num_threads(2)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.alphabet = state['alphabet']
        self.variant = state['variant']
        self.decoder = decoder
        self.model = build_model(len(self.alphabet), self.variant)
        self.model.load_state_dict(state['model'])
        self.model.eval()

    @torch.inference_mode()
    def predict(self, image):
        start = perf_counter()
        ink = preprocess(image)
        tensor = torch.from_numpy(ink).float()[None, None] / 255
        logits = self.model(tensor)[0]
        if self.decoder == 'beam':
            text = beam_decode(logits, self.alphabet)
        else:
            text = decode(logits.argmax(dim=-1).tolist(), self.alphabet)
        return text, ink, (perf_counter() - start) * 1000
