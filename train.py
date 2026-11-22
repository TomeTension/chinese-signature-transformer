"""Train and evaluate CNN-Transformer, CNN-MLP and ViT encoders with CTC."""
import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from recognizer import STRIDE, VISUAL_VARIANTS, build_model, decode, edit_distance


def read_split(root, split):
    with np.load(root / (split + '.npz')) as data:
        return {key: torch.from_numpy(data[key]) for key in data.files}


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')


def measure(pairs):
    return dict(count=len(pairs), exact=sum(p == y for p, y in pairs) / len(pairs),
                cer=sum(edit_distance(p, y) for p, y in pairs) / sum(len(y) for _, y in pairs))


@torch.inference_mode()
def evaluate(model, split, alphabet, device, batch_size):
    model.eval()
    predictions = []
    for batch in split['images'].split(batch_size):
        image = batch.to(device).float()[:, None] / 255
        predictions.extend(model(image).argmax(-1).cpu().tolist())
    references = [''.join(alphabet[i - 1] for i in seq if i) for seq in split['labels'].tolist()]
    pairs = list(zip((decode(p, alphabet) for p in predictions), references))
    metrics = measure(pairs)
    metrics['by_length'] = {str(length): measure([pair for pair in pairs if len(pair[1]) == length])
                            for length in sorted(set(split['lengths'].tolist()))}
    metrics['by_gap'] = {name: measure([pair for pair, value in zip(pairs, split['tight'].tolist()) if value == tight])
                         for name, tight in (('tight', True), ('normal', False))}
    metrics['samples'] = [dict(index=i, target=y, prediction=p) for i, (p, y) in enumerate(pairs)]
    return metrics


def weak_ink_augmentation(image, probability, generator):
    shape = (len(image), 1, 1, 1)
    selected = torch.rand(shape, device=image.device, generator=generator) < probability
    contrast = .55 + .35 * torch.rand(shape, device=image.device, generator=generator)
    mixture = .30 + .45 * torch.rand(shape, device=image.device, generator=generator)
    blurred = F.avg_pool2d(image, 3, stride=1, padding=1)
    weak = contrast * torch.lerp(image, blurred, mixture)
    return torch.where(selected, weak, image)


def train(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    gpu = device.type == 'cuda'
    if gpu:
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.benchmark = True
    alphabet = json.loads((args.data / 'dataset.json').read_text(encoding='utf-8'))['alphabet']
    if args.visual_center_weight and args.variant not in VISUAL_VARIANTS:
        raise ValueError('Visual center supervision requires a multiscale visual encoder.')
    train_data = {name: value.to(device) for name, value in read_split(args.data, 'train').items()
                  if name != 'tight'}
    val = read_split(args.data, 'val')
    model = build_model(len(alphabet), args.variant).to(device)
    if args.init:
        initial = torch.load(args.init, map_location='cpu', weights_only=True)
        base_variant = getattr(model, 'base_variant', None)
        if initial['alphabet'] != alphabet or initial['variant'] not in (args.variant, base_variant):
            raise ValueError('Initialization and training model or character list differ.')
        transfer = initial['variant'] != args.variant
        if transfer:
            # Verify every shared parameter is present before accepting new branch parameters.
            base = build_model(len(alphabet), initial['variant'])
            base.load_state_dict(initial['model'])
        model.load_state_dict(initial['model'], strict=not transfer)
    if args.order_seed is not None:
        torch.manual_seed(args.order_seed)
    if gpu:
        model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01, fused=gpu)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr / 12)
    criterion = nn.CTCLoss(blank=0, zero_infinity=False)
    ink_seed = args.seed if args.order_seed is None else args.order_seed
    ink_rng = torch.Generator(device=device).manual_seed(ink_seed + 1)
    meta = dict(variant=args.variant, parameters=sum(p.numel() for p in model.parameters()),
                hardware=torch.cuda.get_device_name() if gpu else platform.processor(),
                software=f'Python {platform.python_version()}, PyTorch {torch.__version__}, {platform.system()}',
                seed=args.seed, batch_size=args.batch, epochs=args.epochs, lr=args.lr,
                optimizer='AdamW', center_weight=args.center_weight, alphabet_size=len(alphabet),
                boundary_weight=args.boundary_weight, initialization=args.init.name if args.init else None,
                order_seed=args.order_seed, visual_center_weight=args.visual_center_weight,
                weak_ink_probability=args.weak_ink_probability)
    args.out.mkdir(parents=True, exist_ok=True)
    save_json(args.out / 'config.json', meta)
    print(json.dumps(meta, ensure_ascii=False), flush=True)
    history = []
    best = (float('inf'), 0)
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        index = torch.randperm(len(train_data['images']), device=device)
        model.train()
        summed_loss = torch.zeros(3, device=device)
        lr = optimizer.param_groups[0]['lr']
        for rows in index.split(args.batch):
            sequence = train_data['labels'][rows].long()
            lengths = train_data['lengths'][rows].long()
            columns = train_data['columns'][rows].long() * STRIDE // model.time_stride
            image = train_data['images'][rows, None].float() / 255
            if args.weak_ink_probability:
                image = weak_ink_augmentation(image, args.weak_ink_probability, ink_rng)
            if gpu:
                image = image.contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=gpu and torch.cuda.is_bf16_supported()):
                if args.visual_center_weight:
                    logits, visual_logits = model(image, return_visual=True)
                else:
                    logits = model(image)
            logits = logits.float()
            frames = torch.full_like(lengths, logits.shape[1])
            log_probs = logits.log_softmax(-1)
            ctc = criterion(log_probs.transpose(0, 1), sequence, frames, lengths)
            center_indices = columns[:, :, None].expand(-1, -1, logits.shape[-1])
            centers = logits.gather(1, center_indices)
            center_loss = F.cross_entropy(centers.flatten(0, 1), sequence.flatten(), ignore_index=0)
            loss = ctc + args.center_weight * center_loss
            if args.visual_center_weight:
                visual_centers = visual_logits.float().gather(1, center_indices)
                visual_loss = F.cross_entropy(visual_centers.flatten(0, 1), sequence.flatten(), ignore_index=0)
                loss = loss + args.visual_center_weight * visual_loss
            if args.boundary_weight:
                left, right = columns[:, :-1], columns[:, 1:]
                repeated = (sequence[:, 1:] == sequence[:, :-1]) & (sequence[:, 1:] != 0) & (right - left > 1)
                midpoints = (left + right) // 2
                blank_cost = -log_probs[..., 0].gather(1, midpoints)
                loss = loss + args.boundary_weight * (blank_cost * repeated).sum() / repeated.sum().clamp_min(1)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            summed_loss += torch.stack([loss.detach(), ctc.detach(), center_loss.detach()]) * len(rows)
        schedule.step()
        validation = evaluate(model, val, alphabet, device, args.batch)
        mean, ctc_mean, center_mean = (summed_loss / len(index)).tolist()
        record = dict(epoch=epoch, loss=mean, ctc=ctc_mean, center_loss=center_mean, lr=lr,
                      val_cer=validation['cer'], val_exact=validation['exact'], seconds=perf_counter() - started)
        history.append(record)
        save_json(args.out / 'history.json', history)
        print(f"{args.variant} epoch {epoch:02d}  loss={mean:.4f}  CER={validation['cer']:.2%}  "
              f"EM={validation['exact']:.2%}  {record['seconds']:.1f}s", flush=True)
        candidate = (validation['cer'], -validation['exact'])
        if candidate < best:
            best = candidate
            checkpoint = args.out / 'best.tmp'
            torch.save(dict(alphabet=alphabet, variant=args.variant, model=model.state_dict(), epoch=epoch), checkpoint)
            checkpoint.replace(args.out / 'best.pt')

    checkpoint = torch.load(args.out / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model'])
    test = evaluate(model, read_split(args.data, 'test'), alphabet, device, args.batch)
    test['epoch'] = checkpoint['epoch']
    save_json(args.out / 'test.json', test)
    print({key: value for key, value in test.items() if key != 'samples'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=['transformer', 'local', 'vit', 'vit-dense', 'transformer-robust',
                                              'glyph-transformer', *VISUAL_VARIANTS],
                        default='transformer')
    parser.add_argument('--data', type=Path, default=Path('data/prepared'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--epochs', type=int, default=16)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--lr', type=float, default=.0015)
    parser.add_argument('--center-weight', type=float, default=.6)
    parser.add_argument('--visual-center-weight', type=float, default=0.)
    parser.add_argument('--weak-ink-probability', type=float, default=0.)
    parser.add_argument('--boundary-weight', type=float, default=0.)
    parser.add_argument('--init', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--order-seed', type=int, help='在模型初始化之后重置批次顺序与 dropout 随机种子')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.weak_ink_probability <= 1:
        parser.error('--weak-ink-probability must be between 0 and 1')
    args.out = args.out or Path('runs') / args.variant
    train(args)
