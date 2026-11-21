"""Prepare single-glyph pretraining and expanded signature training with fixed evaluation files."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from data import SEED, collect, pack
from glyph_refine import glyph_canvas
from recognizer import HEIGHT


def glyph_dataset(bank, alphabet, output):
    images, labels = [], []
    for index, char in enumerate(alphabet):
        for glyph in bank[char]:
            images.append(glyph_canvas(glyph, HEIGHT))
            labels.append(index)
    np.savez_compressed(output, images=np.stack(images), labels=np.array(labels, dtype='int16'))
    return len(labels)


def prepare(source, gnt, output, extra_writers):
    if output.resolve() == source.resolve():
        raise ValueError('Use a new output directory to preserve the reference split.')
    meta = json.loads((source / 'dataset.json').read_text(encoding='utf-8'))
    abc = meta['alphabet']
    train, writers = collect(gnt, 'train', set(abc))
    if writers != meta['writers']['train']:
        raise ValueError('Original training writers differ from the reference experiment.')
    if extra_writers:
        extra, extra_names = collect(gnt, 'train_extra', set(abc))
        existing = {name for split in meta['writers'].values() for name in split}
        if len(extra_names) != extra_writers or set(extra_names) & existing:
            raise ValueError('Additional training writers overlap or their count differs.')
        for char in abc:
            train[char].extend(extra[char])
        meta['writers']['train'] += extra_names
    validation, val_names = collect(gnt, 'val', set(abc))
    if val_names != meta['writers']['val']:
        raise ValueError('The source validation writers differ.')
    output.mkdir(parents=True, exist_ok=True)
    meta['glyphs']['train'] = glyph_dataset(train, abc, output / 'glyph_train.npz')
    val_glyphs = glyph_dataset(validation, abc, output / 'glyph_val.npz')
    print(f'Glyphs prepared: {meta["glyphs"]["train"]} train and {val_glyphs} validation.', flush=True)
    for split in ('val', 'test'):
        copyfile(source / f'{split}.npz', output / f'{split}.npz')
    if extra_writers:
        pack(train, abc, meta['sequences']['train'], SEED, output / 'train.npz')
    else:
        copyfile(source / 'train.npz', output / 'train.npz')
    (output / 'dataset.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'{len(meta["writers"]["train"])} writers; {meta["sequences"]["train"]} training sequences.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/expanded'))
    parser.add_argument('--gnt', type=Path, default=Path('data/casia'))
    parser.add_argument('--out', type=Path, default=Path('data/glyph'))
    parser.add_argument('--extra-writers', type=int, default=56)
    args = parser.parse_args()
    prepare(args.source, args.gnt, args.out, args.extra_writers)
