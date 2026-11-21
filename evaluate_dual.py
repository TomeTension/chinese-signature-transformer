"""Compare greedy and beam decoding on the same logits and record error subgroups."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ctc import beam_decode
from recognizer import build_model, decode
from train import measure, read_split


@torch.inference_mode()
def score(model, data, alphabet, device):
    references = [''.join(alphabet[token - 1] for token in row if token) for row in data['labels'].tolist()]
    predictions = {'greedy': [], 'beam': []}
    per_item = []
    for batch in data['images'].split(128):
        image = batch.to(device).float()[:, None] / 255
        logits = model(image).cpu()
        predictions['greedy'].extend(decode(row, alphabet) for row in logits.argmax(-1).tolist())
        for row in logits:
            started = perf_counter()
            predictions['beam'].append(beam_decode(row, alphabet))
            per_item.append((perf_counter() - started) * 1000)

    tight = data['tight'].tolist()
    repeated = [any(a == b for a, b in zip(ref, ref[1:])) for ref in references]
    report = {}
    for decoder, outputs in predictions.items():
        pairs = list(zip(outputs, references))
        metrics = measure(pairs)
        for name, mask in [('tight', tight), ('normal', [not t for t in tight]), ('repeated', repeated)]:
            subset = [pair for pair, include in zip(pairs, mask) if include]
            if subset:
                metrics[name] = measure(subset)
        for length in sorted(set(map(len, references))):
            metrics[f'length_{length}'] = measure([pair for pair in pairs if len(pair[1]) == length])
        report[decoder] = metrics
    report['beam']['decode_ms_p50'] = float(np.median(per_item))
    report['beam']['decode_ms_p95'] = float(np.percentile(per_item, 95))
    samples = [dict(index=i, target=ref, greedy=g, beam=b)
               for i, (ref, g, b) in enumerate(zip(references, predictions['greedy'], predictions['beam']))]
    return report, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--data', type=Path, default=Path('data/expanded'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    alphabet = state['alphabet']
    if alphabet != json.loads((args.data / 'dataset.json').read_text(encoding='utf-8'))['alphabet']:
        raise ValueError('The checkpoint and dataset character lists differ.')
    model = build_model(len(alphabet), state['variant']).to(device)
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.benchmark = True
        model.to(memory_format=torch.channels_last)
    model.load_state_dict(state['model'])
    model.eval()
    result = dict(variant=state['variant'], epoch=state['epoch'], beam_width=8, frame_top_k=8)
    for split in ('val', 'test'):
        metrics, samples = score(model, read_split(args.data, split), alphabet, device)
        result[split] = metrics
        print(split, {mode: {key: values[key] for key in ('cer', 'exact')} for mode, values in metrics.items()},
              flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    args.out.with_name(args.out.stem + '_samples.json').write_text(json.dumps(samples, ensure_ascii=False),
                                                                 encoding='utf-8')


if __name__ == '__main__':
    main()
