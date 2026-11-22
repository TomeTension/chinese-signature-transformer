"""Compare the surname prior on fixed test short strings and synthetic name forms."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from ctc import beam_candidates
from data import collect, compose
from glyph_refine import refinement_scores
from recognizer import VIEW_MODES, build_model, inference_logits
from surname_prior import PROJECT_COMPOUND, PROJECT_SINGLE, REPORT_SINGLE, SurnamePrior
from train import measure


GIVEN = frozenset('家国伟芳娜敏静丽强磊军洋勇艳杰娟涛明超秀霞平桂英华玉红玲建兰锋俊欣怡宇轩浩然子涵墨诺梓晨曦雨桐萱语彤亦辰睿泽瑞沐瑶思源逸帆梦琪婷')
STRENGTHS = (0., .25, .5, .75, 1., 1.25, 1.5, 2.)


def prefix_edits(reference, prediction, count):
    """Minimize total edits, then preserve the marked prefix if alignments tie."""
    states = [[(0, 0, 0, 0)] * (len(prediction) + 1) for _ in range(len(reference) + 1)]
    for i in range(len(reference) + 1):
        for j in range(len(prediction) + 1):
            options = []
            if i and j:
                cost, changed, inserted, deleted = states[i - 1][j - 1]
                different = reference[i - 1] != prediction[j - 1]
                options.append((cost + different, changed + (different and i <= count), inserted, deleted))
            if i:
                cost, changed, inserted, deleted = states[i - 1][j]
                options.append((cost + 1, changed + (i <= count), inserted, deleted + (i <= count)))
            if j:
                cost, changed, inserted, deleted = states[i][j - 1]
                options.append((cost + 1, changed, inserted + (i < count), deleted))
            if options:
                states[i][j] = min(options)
    _, changed, inserted, deleted = states[-1][-1]
    return changed - deleted, deleted, inserted


def fixed_examples(path, alphabet):
    with np.load(path) as dataset:
        images = dataset['images']
        references = [''.join(alphabet[token - 1] for token in row if token) for row in dataset['labels']]
    example_groups = []
    surname_lengths = []
    for ref in references:
        length = 2 if len(ref) >= 3 and ref[:2] in PROJECT_COMPOUND else int(ref[0] in PROJECT_SINGLE)
        example_groups.append('legacy_surname' if length else 'other_prefix')
        surname_lengths.append(length or 1)
    return images, references, surname_lengths, example_groups


def name_examples(gnt, split, alphabet, prior):
    bank, _ = collect(gnt, split, set(alphabet))
    rng = np.random.default_rng(9431 if split == 'val' else 9432)
    pools = (('reported_single', prior.single & REPORT_SINGLE, 650),
             ('extended_single', prior.single - REPORT_SINGLE, 200),
             ('compound', prior.compound, 150))
    given = sorted(GIVEN & set(bank))
    images, references, lengths, groups = [], [], [], []
    for group, names, count in pools:
        names = sorted(name for name in names if all(char in bank for char in name))
        for _ in range(count):
            surname = str(rng.choice(names))
            suffix = ''.join(rng.choice(given, size=1 if rng.random() < .20 else 2))
            reference = surname + suffix
            glyphs = [bank[char][rng.integers(len(bank[char]))] for char in reference]
            images.append(compose(glyphs, rng, rng.random() < .35)[0])
            references.append(reference)
            lengths.append(len(surname))
            groups.append(group)
    return np.stack(images), references, lengths, groups


@torch.inference_mode()
def predictions(model, classifier, alphabet, images, prior, strengths, device, views='single'):
    outputs = {strength: [] for strength in strengths}
    for images_batch in torch.from_numpy(images).split(128):
        image = images_batch.to(device).float()[:, None] / 255
        logits = inference_logits(model, image, views).cpu()
        for ink, row in zip(images_batch.numpy(), logits):
            candidates = beam_candidates(row, alphabet)
            scores_by_text = {}
            for strength in outputs:
                text = prior.rerank(candidates, strength)
                if text not in scores_by_text:
                    scores_by_text[text] = refinement_scores(ink, row, text, alphabet, model.time_stride, classifier)
                scores = scores_by_text[text]
                if scores is not None:
                    text = ''.join(alphabet[i] for i in prior.rescore_glyphs(scores, strength))
                outputs[strength].append(text)
    return outputs


def summarize(references, decoded, lengths, groups):
    results = {}
    for group in ('all', *sorted(set(groups))):
        items = [(ref, pred, length) for ref, pred, length, label in zip(references, decoded, lengths, groups)
                 if group == 'all' or label == group]
        metrics = measure([(pred, ref) for ref, pred, _ in items])
        counts = Counter()
        for ref, pred, length in items:
            replaced, deleted, inserted = prefix_edits(ref, pred, length)
            counts['replace_or_delete'] += bool(replaced or deleted)
            counts['replace'] += bool(replaced)
            counts['delete'] += bool(deleted)
            counts['insertion_only'] += bool(inserted and not (replaced or deleted))
            counts['prefix_error'] += bool(replaced or deleted or inserted)
        results[group] = dict(**metrics, **counts)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/glyph'))
    parser.add_argument('--gnt', type=Path, default=Path('data/casia'))
    parser.add_argument('--checkpoint', type=Path, default=Path('weights/glyph-transformer.pt'))
    parser.add_argument('--glyph-init', type=Path, default=Path('weights/glyph-init.pt'))
    parser.add_argument('--views', choices=VIEW_MODES, default='single')
    parser.add_argument('--strength', type=float, help='固定姓名模式的先验强度，不在验证集重新选取')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.strength is not None and (not np.isfinite(args.strength) or args.strength < 0):
        parser.error('--strength must be finite and nonnegative')
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.benchmark = True
    main_state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    glyph_state = torch.load(args.glyph_init, map_location='cpu', weights_only=True)
    alphabet = main_state['alphabet']
    if glyph_state['alphabet'] != alphabet:
        raise ValueError('Sequence and glyph alphabet differ.')
    model = build_model(len(alphabet), main_state['variant']).to(device)
    if device.type == 'cuda':
        model.to(memory_format=torch.channels_last)
    model.load_state_dict(main_state['model'])
    model.eval()
    classifier = build_model(len(alphabet), glyph_state['variant']).eval()
    classifier.load_state_dict(glyph_state['model'])
    prior = SurnamePrior(alphabet)
    images, refs, lengths, groups = name_examples(args.gnt, 'val', alphabet, prior)
    strengths = STRENGTHS if args.strength is None else (0., args.strength)
    output = predictions(model, classifier, alphabet, images, prior, strengths, device, args.views)
    val = {strength: summarize(refs, preds, lengths, groups) for strength, preds in output.items()}
    chosen = args.strength
    if chosen is None:
        chosen = min(strengths, key=lambda value: (val[value]['all']['prefix_error'], val[value]['all']['cer'], value))
    print('Validation', {strength: (value['all']['prefix_error'], value['all']['cer'])
                         for strength, value in val.items()}, 'selected', chosen, flush=True)
    result = dict(strength=chosen, views=args.views, single_count=len(prior.single),
                  compound_count=len(prior.compound), validation=val)
    details = {}
    for label, data in [('fixed_test', fixed_examples(args.data / 'test.npz', alphabet)),
                        ('name_test', name_examples(args.gnt, 'test', alphabet, prior))]:
        images, refs, lengths, groups = data
        outputs = predictions(model, classifier, alphabet, images, prior, (0., chosen), device, args.views)
        result[label] = {key: summarize(refs, outputs[strength], lengths, groups)
                         for key, strength in [('default', 0.), ('surname', chosen)]}
        details[label] = [dict(index=i, target=ref, default=first, surname=second, size=size, group=group)
                          for i, (ref, first, second, size, group) in enumerate(
                              zip(refs, outputs[0.], outputs[chosen], lengths, groups)) if first != second]
        print(label, result[label], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    args.out.with_name(args.out.stem + '_cases.json').write_text(json.dumps(details, ensure_ascii=False, indent=2),
                                                                encoding='utf-8')


if __name__ == '__main__':
    main()
