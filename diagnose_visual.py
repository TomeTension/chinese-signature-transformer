"""Measure visual evidence at known character centers and perturb the trained skips."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from recognizer import STRIDE, build_model, decode
from train import measure, read_split


@torch.inference_mode()
def evaluate_logits(model, data, alphabet, device, stress=False):
    predictions = []
    total, correct, top_three, local_correct = 0, 0, 0, 0
    for images, labels, columns in zip(*(data[key].split(128) for key in ('images', 'labels', 'columns'))):
        image = images.to(device).float()[:, None] / 255
        if stress:
            blurred = F.avg_pool2d(image, 3, stride=1, padding=1)
            image = .55 * (.40 * image + .60 * blurred)
        if hasattr(model, 'detail_project'):
            logits, local = model(image, return_visual=True)
        else:
            logits = model(image)
            local = model.output(model.tokens(image))
        logits = logits.cpu()
        predictions.extend(decode(row, alphabet) for row in logits.argmax(-1).tolist())
        index = columns.long() * STRIDE // model.time_stride
        at_centers = logits.gather(1, index[..., None].expand(-1, -1, logits.shape[-1]))
        keep = labels > 0
        targets = labels[keep]
        ranked = at_centers[keep][:, 1:].topk(3, dim=-1).indices + 1
        local_centers = local.cpu().gather(1, index[..., None].expand(-1, -1, local.shape[-1]))
        local_correct += ((local_centers[keep][:, 1:].argmax(dim=-1) + 1) == targets).sum().item()
        total += len(targets)
        correct += (ranked[:, 0] == targets).sum().item()
        top_three += (ranked == targets[:, None]).any(dim=1).sum().item()
    refs = [''.join(alphabet[token - 1] for token in row if token) for row in data['labels'].tolist()]
    result = measure(list(zip(predictions, refs)))
    return dict(**result, center_count=total, center_top1=correct / total, center_top3=top_three / total,
                visual_center_top1=local_correct / total)


@torch.inference_mode()
def trial(path, val, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    variant, alphabet = state['variant'], state['alphabet']
    model = build_model(len(alphabet), variant).to(device).eval()
    if device.type == 'cuda':
        model.to(memory_format=torch.channels_last)
    model.load_state_dict(state['model'])
    result = {'variant': variant, 'clean': evaluate_logits(model, val, alphabet, device),
              'stress': evaluate_logits(model, val, alphabet, device, stress=True)}
    # These interventions measure dependence on a trained branch, not a retraining ablation.
    if variant in ('visual-reinject', 'visual-supervised', 'visual-augmented'):
        for label, branch in [('no_reinjection', model.visual_project), ('no_pyramid', model.detail_project)]:
            original = branch.weight.detach().clone()
            branch.weight.zero_()
            result[label] = evaluate_logits(model, val, alphabet, device)
            branch.weight.copy_(original)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--data', type=Path, default=Path('data/visual'))
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    held_out = read_split(args.data, args.split)
    results = {}
    for path in args.checkpoints:
        key = path.parent.name if path.name == 'best.pt' else path.stem
        results[key] = trial(path, held_out, device)
        print(key, results[key], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
