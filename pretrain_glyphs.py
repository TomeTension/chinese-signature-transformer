"""Learn isolated handwritten glyphs before training the sequence encoder."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from recognizer import build_model


def augment(image):
    count = image.shape[0]
    transform = torch.randn(count, 2, 3, device=image.device).clamp(-2., 2.)
    transform *= image.new_tensor([[.07, .10, .10], [.10, .07, .10]])
    transform[:, 0, 0] += 1
    transform[:, 1, 1] += 1
    grid = F.affine_grid(transform, image.shape, align_corners=False)
    warped = F.grid_sample(image, grid, align_corners=False)
    contrast = 1 - .55 * torch.rand(count, 1, 1, 1, device=image.device)
    return warped * contrast


def glyphs(directory, split, device):
    with np.load(directory / f'glyph_{split}.npz') as data:
        return torch.from_numpy(data['images']).to(device), torch.from_numpy(data['labels']).to(device).long()


@torch.inference_mode()
def accuracy(model, images, labels, batch):
    model.eval()
    correct = 0
    for image, target in zip(images.split(batch), labels.split(batch)):
        scores = model.glyph_logits(image[:, None].float() / 255)
        correct += (scores.argmax(-1) == target).sum().item()
    return correct / len(labels)


def pretrain(args):
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    gpu = device.type == 'cuda'
    if gpu:
        torch.set_float32_matmul_precision('high')
    alphabet = json.loads((args.data / 'dataset.json').read_text(encoding='utf-8'))['alphabet']
    images, labels = glyphs(args.data, 'train', device)
    val_image, val_label = glyphs(args.data, 'val', device)
    variant = 'glyph-transformer'
    model = build_model(len(alphabet), variant).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01, fused=gpu)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00015)
    args.out.mkdir(parents=True, exist_ok=True)
    history, best = [], -1.
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        cumulative_loss = torch.zeros((), device=device)
        model.train()
        for indices in torch.randperm(len(labels), device=device).split(args.batch):
            image = augment(images[indices, None].float() / 255).contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=gpu and torch.cuda.is_bf16_supported()):
                scores = model.glyph_logits(image)
                loss = F.cross_entropy(scores.float(), labels[indices], label_smoothing=.04)
            loss.backward()
            optimizer.step()
            cumulative_loss += loss.detach() * len(indices)
        scheduler.step()
        value = accuracy(model, val_image, val_label, args.batch)
        history.append(dict(epoch=epoch, loss=(cumulative_loss / len(labels)).item(), val_accuracy=value,
                            seconds=perf_counter() - started))
        print(history[-1], flush=True)
        if value > best:
            best = value
            torch.save(dict(alphabet=alphabet, variant=variant, model=model.state_dict(), epoch=epoch),
                       args.out / 'glyph_init.pt')
        (args.out / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/glyph'))
    parser.add_argument('--out', type=Path, default=Path('runs/glyph-pretrain'))
    parser.add_argument('--epochs', type=int, default=14)
    parser.add_argument('--batch', type=int, default=192)
    parser.add_argument('--cpu', action='store_true')
    pretrain(parser.parse_args())
