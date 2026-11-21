"""Regenerate training data using validation-mined confusions and difficult spacing."""
import argparse
from collections import Counter
import json
from pathlib import Path
from shutil import copyfile

import torch

from data import SEED, collect, pack
from recognizer import build_model
from train import evaluate, read_split


def prepare(source, gnt, output, checkpoint):
    if source.resolve() == output.resolve():
        raise ValueError('Use a separate output directory for the new training corpus.')
    torch.set_num_threads(4)
    metadata = json.loads((source / 'dataset.json').read_text(encoding='utf-8'))
    alphabet = metadata['alphabet']
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state['alphabet'] != alphabet:
        raise ValueError('The checkpoint and source character lists differ.')
    model = build_model(len(alphabet), state['variant'])
    model.load_state_dict(state['model'])
    validation = evaluate(model, read_split(source, 'val'), alphabet, torch.device('cpu'), 128)
    substitutions = Counter()
    for result in validation['samples']:
        target, prediction = result['target'], result['prediction']
        if len(target) == len(prediction):
            differences = [(a, b) for a, b in zip(target, prediction) if a != b]
            if len(differences) == 1:
                substitutions.update(differences)
    ambiguous = substitutions.most_common(40)
    if not ambiguous:
        raise ValueError('No single-character confusions were found in validation.')
    hard_chars = ''.join(sorted({char for pair, _ in ambiguous for char in pair}))
    bank, writers = collect(gnt, 'train', set(alphabet))
    if writers != metadata['writers']['train'] or set(bank) != set(alphabet):
        raise ValueError('The training writer or character pool differs from the reference experiment.')
    output.mkdir(parents=True, exist_ok=True)
    pack(bank, alphabet, metadata['sequences']['train'], SEED, output / 'train.npz', hard_chars)
    for split in ('val', 'test'):
        copyfile(source / (split + '.npz'), output / (split + '.npz'))
    metadata['training_recipe'] = dict(tight_probability=.55, repeat_probability_given_length_ge_3=.16,
                                       hard_character_probability=.20, hard_chars=hard_chars,
                                       validation_single_substitutions=ambiguous)
    (output / 'dataset.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Prepared {metadata["sequences"]["train"]} sequences using {len(hard_chars)} mined characters.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/expanded'))
    parser.add_argument('--gnt', type=Path, default=Path('data/casia'))
    parser.add_argument('--out', type=Path, default=Path('data/robust'))
    parser.add_argument('--checkpoint', type=Path, default=Path('runs/expanded-transformer/best.pt'))
    args = parser.parse_args()
    prepare(args.source, args.gnt, args.out, args.checkpoint)
