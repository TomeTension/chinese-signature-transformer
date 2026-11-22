"""Transformer and ViT encoders with CTC decoding for short signatures."""
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn

from ctc import beam_candidates, beam_decode
from glyph_refine import refine, refinement_scores
from surname_prior import SURNAME_STRENGTH, SurnamePrior

ROOT = Path(__file__).resolve().parent
HEIGHT, WIDTH, STRIDE = 40, 176, 4
CKPT = ROOT / 'weights' / 'signature.pt'
GLYPH_INIT = ROOT / 'weights' / 'glyph-init.pt'
DEFAULT_MODEL = 'visual-reinject'
DEFAULT_VIEWS = 'vertical'
VIEW_MODES = ('single', 'vertical')
CHECKPOINTS = {'transformer': CKPT, 'transformer-robust': ROOT / 'weights' / 'transformer-robust.pt',
               'vit': ROOT / 'weights' / 'vit.pt', 'vit-dense': ROOT / 'weights' / 'vit-dense.pt',
               'glyph-transformer': ROOT / 'weights' / 'glyph-transformer.pt',
               'visual-reinject': ROOT / 'weights' / 'visual-reinject.pt',
               'visual-augmented': ROOT / 'weights' / 'visual-augmented.pt'}
MODEL_LABELS = {'transformer': 'CNN + Transformer + CTC', 'local': 'CNN–MLP + CTC', 'vit': 'ViT + CTC',
                'vit-dense': 'ViT（步幅 4） + CTC', 'transformer-robust': 'CNN + Transformer（困难样本） + CTC',
                'glyph-transformer': '字形预训练 Transformer + CTC',
                'visual-pyramid': '多尺度笔画 Transformer + CTC',
                'visual-reinject': '视觉重注入 Transformer + CTC',
                'visual-supervised': '笔画监督 Transformer + CTC',
                'visual-augmented': '弱笔迹增强 Transformer + CTC'}
VISUAL_VARIANTS = ('visual-pyramid', 'visual-reinject', 'visual-supervised', 'visual-augmented')
GLYPH_VARIANTS = ('glyph-transformer', *VISUAL_VARIANTS)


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


class ResidualStrokeBlock(nn.Module):
    def __init__(self, incoming, outgoing, stride):
        super().__init__()
        self.main = nn.Sequential(nn.Conv2d(incoming, outgoing, 3, stride, 1, bias=False),
                                  nn.BatchNorm2d(outgoing), nn.GELU(),
                                  nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(outgoing))
        self.shortcut = nn.Sequential(nn.Conv2d(incoming, outgoing, 1, stride, bias=False),
                                      nn.BatchNorm2d(outgoing))
        self.activation = nn.GELU()

    def forward(self, image):
        return self.activation(self.main(image) + self.shortcut(image))


class GlyphTransformer(nn.Module):
    """Share stroke features and class embeddings across glyph and sequence training."""
    time_stride = STRIDE

    def __init__(self, classes):
        super().__init__()
        self.features = nn.Sequential(ResidualStrokeBlock(1, 32, (2, 2)),
                                      ResidualStrokeBlock(32, 64, (2, 2)),
                                      ResidualStrokeBlock(64, 96, (2, 1)))
        self.project = nn.Linear(96 * 5, 144)
        self.position = nn.Parameter(torch.empty(1, WIDTH // STRIDE, 144))
        nn.init.trunc_normal_(self.position, std=.02)
        layer = nn.TransformerEncoderLayer(144, 4, 288, .1, activation='gelu',
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(144), nn.Linear(144, classes + 1))

    def tokens(self, image):
        return self.project(self.features(image).permute(0, 3, 1, 2).flatten(2))

    def glyph_logits(self, image):
        return self.output(self.tokens(image).mean(dim=1))[:, 1:]

    def forward(self, image):
        return self.output(self.encoder(self.tokens(image) + self.position))


class StrokePyramidTransformer(GlyphTransformer):
    """Fuse stroke features across CNN stages and optionally restore them late."""
    base_variant = 'glyph-transformer'

    def __init__(self, classes, reinject=False):
        super().__init__(classes)
        self.detail_norm = nn.LayerNorm((32 + 64) * 5)
        self.detail_project = nn.Linear((32 + 64) * 5, 144, bias=False)
        nn.init.zeros_(self.detail_project.weight)
        self.reinject = reinject
        if reinject:
            self.visual_norm = nn.LayerNorm(144)
            self.visual_project = nn.Linear(144, 144, bias=False)
            self.reinjection_gate = nn.Linear(144, 144)
            nn.init.zeros_(self.visual_project.weight)
            nn.init.zeros_(self.reinjection_gate.weight)
            nn.init.constant_(self.reinjection_gate.bias, -2.)

    def tokens(self, image):
        early = self.features[0](image)
        middle = self.features[1](early)
        deep = self.features[2](middle)
        # Pool onto the same 5×44 grid, without interpolation across token boundaries.
        shallow = nn.functional.avg_pool2d(early, (4, 2))
        mid = nn.functional.avg_pool2d(middle, (2, 1))
        detail = torch.cat((shallow, mid), dim=1).permute(0, 3, 1, 2).flatten(2)
        base = self.project(deep.permute(0, 3, 1, 2).flatten(2))
        return base + self.detail_project(self.detail_norm(detail))

    def forward(self, image, return_visual=False):
        visual = self.tokens(image)
        positioned = visual + self.position
        if not self.reinject:
            context = self.encoder(positioned)
        else:
            # Reuse the same pre-context stroke evidence after each of the last two blocks.
            local = self.visual_project(self.visual_norm(visual))
            context = self.encoder.layers[0](positioned)
            for layer in self.encoder.layers[1:]:
                context = layer(context)
                context = context + self.reinjection_gate(context).sigmoid() * local
        logits = self.output(context)
        if return_visual:
            return logits, self.output(visual)
        return logits


def build_model(classes, variant):
    if variant == 'vit':
        return VisionTransformer(classes)
    if variant == 'vit-dense':
        return VisionTransformer(classes, time_stride=STRIDE)
    if variant == 'transformer-robust':
        return SignatureNet(classes)
    if variant == 'glyph-transformer':
        return GlyphTransformer(classes)
    if variant in VISUAL_VARIANTS:
        return StrokePyramidTransformer(classes, reinject=variant != 'visual-pyramid')
    return SignatureNet(classes, variant)


def decode(path, alphabet):
    # Merge neighboring repeats before removing blank, so A, blank, A stays AA.
    return ''.join(alphabet[value - 1] for index, value in enumerate(path)
                   if value and (index == 0 or value != path[index - 1]))


def inference_logits(model, image, views='single'):
    if views == 'single':
        return model(image)
    if views != 'vertical':
        raise ValueError(f'Unknown inference views: {views}')
    # Shift only vertically, so every view retains the same horizontal CTC grid.
    up = nn.functional.pad(image[:, :, 1:], (0, 0, 0, 1))
    down = nn.functional.pad(image[:, :, :-1], (0, 0, 1, 0))
    logits = model(torch.cat((image, up, down)))
    return logits.unflatten(0, (3, image.shape[0])).float().log_softmax(-1).mean(0)


def edit_distance(source, target):
    row = list(range(len(target) + 1))
    for i, source_char in enumerate(source, 1):
        next_row = [i]
        for j, target_char in enumerate(target, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (source_char != target_char)))
        row = next_row
    return row[-1]


class Predictor:
    def __init__(self, checkpoint=CHECKPOINTS[DEFAULT_MODEL], decoder=None, views=None):
        torch.set_num_threads(2)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.alphabet = state['alphabet']
        self.variant = state['variant']
        self.views = views or (DEFAULT_VIEWS if self.variant == DEFAULT_MODEL else 'single')
        self.model = build_model(len(self.alphabet), self.variant)
        self.model.load_state_dict(state['model'])
        self.model.eval()
        self.glyph_classifier = None
        self.surname_prior = None
        self.set_decoder(decoder or ('glyph' if 'glyph' in self.decoders else 'beam'))

    @property
    def decoders(self):
        if self.variant in GLYPH_VARIANTS and GLYPH_INIT.is_file():
            return ('greedy', 'beam', 'glyph', 'surname')
        return ('greedy', 'beam')

    def set_decoder(self, decoder):
        if decoder not in self.decoders:
            raise ValueError(f'{decoder} is unavailable for this model or its glyph weights are missing.')
        if decoder in ('glyph', 'surname') and self.glyph_classifier is None:
            state = torch.load(GLYPH_INIT, map_location='cpu', weights_only=True)
            if (state['variant'], state['alphabet']) != ('glyph-transformer', self.alphabet):
                raise ValueError('Glyph classifier and signature model differ.')
            classifier = build_model(len(self.alphabet), state['variant'])
            classifier.load_state_dict(state['model'])
            self.glyph_classifier = classifier.eval()
        if decoder == 'surname' and self.surname_prior is None:
            self.surname_prior = SurnamePrior(self.alphabet)
        self.decoder = decoder

    @torch.inference_mode()
    def predict(self, image):
        start = perf_counter()
        ink = preprocess(image)
        tensor = torch.from_numpy(ink).float()[None, None] / 255
        logits = inference_logits(self.model, tensor, self.views)[0]
        if self.decoder == 'greedy':
            text = decode(logits.argmax(dim=-1).tolist(), self.alphabet)
        elif self.decoder == 'surname':
            candidates = beam_candidates(logits, self.alphabet)
            text = self.surname_prior.rerank(candidates, SURNAME_STRENGTH)
            scores = refinement_scores(ink, logits, text, self.alphabet, self.model.time_stride, self.glyph_classifier)
            if scores is not None:
                initial = self.surname_prior.rescore_glyphs(scores, SURNAME_STRENGTH)
                text = ''.join(self.alphabet[char] for char in initial)
        else:
            text = beam_decode(logits, self.alphabet)
            if self.decoder == 'glyph':
                text = refine(ink, logits, text, self.alphabet, self.model.time_stride, self.glyph_classifier)
        return text, ink, (perf_counter() - start) * 1000
