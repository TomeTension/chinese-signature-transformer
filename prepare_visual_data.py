"""Resample training short strings for the visual encoder ablation."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

from data import collect, pack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/glyph'))
    parser.add_argument('--gnt', type=Path, default=Path('data/casia'))
    parser.add_argument('--out', type=Path, default=Path('data/visual'))
    parser.add_argument('--seed', type=int, default=202606)
    args = parser.parse_args()
    if args.source.resolve() == args.out.resolve():
        raise ValueError('Training resampling requires a separate output directory.')
    meta = json.loads((args.source / 'dataset.json').read_text('utf-8'))
    alphabet = meta['alphabet']
    bank, first = collect(args.gnt, 'train', set(alphabet))
    additions, second = collect(args.gnt, 'train_extra', set(alphabet))
    if first + second != meta['writers']['train']:
        raise ValueError('The raw training writers differ from the glyph experiment.')
    for char in alphabet:
        bank[char].extend(additions[char])
    args.out.mkdir(parents=True, exist_ok=True)
    pack(bank, alphabet, meta['sequences']['train'], args.seed, args.out / 'train.npz')
    for split in ('val', 'test'):
        copyfile(args.source / f'{split}.npz', args.out / f'{split}.npz')
    meta['resampled_training_seed'] = args.seed
    (args.out / 'dataset.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Resampled {meta["sequences"]["train"]} sequences from {len(first) + len(second)} writers.', flush=True)


if __name__ == '__main__':
    main()
