"""Lexicon-free CTC prefix beam search in the log domain."""
from collections import defaultdict
from math import exp, inf, log1p


LOG_ZERO = -inf


def log_add(first, second):
    if first == LOG_ZERO or second == LOG_ZERO:
        return max(first, second)
    return max(first, second) + log1p(exp(-abs(first - second)))


def beam_candidates(logits, alphabet, width=8, frame_top_k=8):
    log_probs = logits.float().log_softmax(-1)
    scores, indices = log_probs.topk(min(frame_top_k, log_probs.shape[-1]), dim=-1)
    beam = {(): (0., LOG_ZERO)}
    for row, classes, blank in zip(scores.tolist(), indices.tolist(), log_probs[:, 0].tolist()):
        candidates = [(char, score) for char, score in zip(classes, row) if char != 0]
        next_beam = defaultdict(lambda: [LOG_ZERO, LOG_ZERO])
        for prefix, (p_blank, p_symbol) in beam.items():
            total = log_add(p_blank, p_symbol)
            same = next_beam[prefix]
            same[0] = log_add(same[0], total + blank)
            for char, prob in candidates:
                extended = next_beam[prefix + (char,)]
                if prefix and char == prefix[-1]:
                    # A repeated symbol extends the text only after an intervening blank.
                    same[1] = log_add(same[1], p_symbol + prob)
                    extended[1] = log_add(extended[1], p_blank + prob)
                else:
                    extended[1] = log_add(extended[1], total + prob)
        beam = dict(sorted(next_beam.items(), key=lambda item: log_add(*item[1]), reverse=True)[:width])
    return [(''.join(alphabet[char - 1] for char in prefix), log_add(*scores))
            for prefix, scores in beam.items()]


def beam_decode(logits, alphabet, width=8, frame_top_k=8):
    return beam_candidates(logits, alphabet, width, frame_top_k)[0][0]
