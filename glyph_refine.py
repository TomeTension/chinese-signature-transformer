"""Use local glyph evidence to revisit substitutions after CTC beam decoding."""
import cv2
import numpy as np
import torch


def glyph_canvas(glyph, side):
    height, width = glyph.shape
    scale = (side - 8) / max(height, width)
    width, height = max(1, round(width * scale)), max(1, round(height * scale))
    resized = cv2.resize(glyph, (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((side, side), dtype='uint8')
    left, top = (side - width) // 2, (side - height) // 2
    canvas[top:top + height, left:left + width] = resized
    return canvas


def align_centers(log_probs, target):
    """Find one peak per character in the best CTC path for a given transcript."""
    states = np.zeros(len(target) * 2 + 1, dtype=int)
    states[1::2] = target
    scores = np.full(len(states), -np.inf)
    scores[:2] = log_probs[0, states[:2]]
    can_skip = np.zeros(len(states), dtype=bool)
    can_skip[2:] = (states[2:] != 0) & (states[2:] != states[:-2])
    back = np.zeros((len(log_probs), len(states)), dtype='int8')
    for frame in range(1, len(log_probs)):
        step = np.pad(scores[:-1], (1, 0), constant_values=-np.inf)
        skip = np.where(can_skip, np.pad(scores[:-2], (2, 0), constant_values=-np.inf), -np.inf)
        candidates = np.stack((scores, step, skip))
        back[frame] = candidates.argmax(0)
        scores = candidates.max(0) + log_probs[frame, states]
    if not np.isfinite(scores[-2:]).any():
        return []
    state = len(states) - 2 + scores[-2:].argmax()
    path = [state]
    for frame in range(len(log_probs) - 1, 0, -1):
        state -= back[frame, state]
        path.append(state)
    path = np.asarray(path[::-1])
    centers = []
    for index, token in enumerate(target):
        frames = np.flatnonzero(path == index * 2 + 1)
        if not len(frames):
            return []
        centers.append(frames[log_probs[frames, token].argmax()])
    return centers


def crop_glyphs(ink, centers, stride):
    columns = np.where(ink > 30)[1]
    if not len(columns) or not centers:
        return []
    limit = int(columns.max())
    cuts = [int(columns.min())]
    for previous, following in zip(centers, centers[1:]):
        midpoint = (previous + following) * stride // 2
        radius = max(1, (following - previous) * stride // 4)
        choices = np.arange(max(cuts[-1] + 1, midpoint - radius), min(limit, midpoint + radius) + 1)
        if not len(choices):
            return []
        density = (ink[:, choices] > 35).sum(0)
        cuts.append(choices[(density + .65 * np.abs(choices - midpoint)).argmin()])
    cuts.append(limit + 1)
    crops = []
    for left, right in zip(cuts, cuts[1:]):
        piece = ink[:, left:right]
        y, x = np.where(piece > 30)
        if len(x) < 12 or np.ptp(x) < 2 or np.ptp(y) < 2:
            return []
        crops.append(glyph_canvas(piece[y.min():y.max() + 1, x.min():x.max() + 1], ink.shape[0]))
    return crops


def local_evidence(ink, log_probs, text, char_ids, stride):
    target = [char_ids[char] for char in text]
    if not target:
        return [], []
    centers = align_centers(log_probs, target)
    patches = crop_glyphs(ink, centers, stride)
    if not patches:
        return [], []
    evidence = []
    for center, token in zip(centers, target):
        scores = log_probs[max(0, center - 1):center + 2, 1:].max(0)
        # Keep a small margin for the symbol selected using full sequence evidence.
        scores[token - 1] = scores.max() + .25
        evidence.append(scores)
    return patches, evidence


@torch.inference_mode()
def refinement_scores(ink, logits, text, alphabet, stride, classifier, weight=.75):
    char_ids = {char: index for index, char in enumerate(alphabet, 1)}
    patches, sequence_scores = local_evidence(ink, logits.log_softmax(-1).cpu().numpy(), text, char_ids, stride)
    if not patches:
        return None
    batch = torch.from_numpy(np.stack(patches))[:, None].float() / 255
    glyph_scores = classifier.glyph_logits(batch).log_softmax(-1).numpy()
    return np.stack(sequence_scores) + weight * glyph_scores


def refine(ink, logits, text, alphabet, stride, classifier, weight=.75):
    scores = refinement_scores(ink, logits, text, alphabet, stride, classifier, weight)
    return text if scores is None else ''.join(alphabet[char] for char in scores.argmax(1))
