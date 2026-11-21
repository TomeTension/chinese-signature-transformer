"""Compose short signature proxies from writer-disjoint CASIA-HWDB1.1 glyphs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import struct

import cv2
import numpy as np

from recognizer import HEIGHT, WIDTH, STRIDE, fit_ink


SEED = 2026
VOCAB = (
    '王李张刘陈杨黄赵吴周徐孙马朱胡林郭何高罗郑梁谢宋唐许邓韩曹彭曾肖萧田董袁潘于蒋蔡'
    '余杜叶程魏苏吕丁任卢姚沈钟姜崔谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯'
    '龙史陶黎贺顾毛郝龚邵万钱戴严莫孔向汤常武乔施冯冉聂洪邢易温文齐康颜纪蓝童俞章葛柏'
    '阿欧阳司马上官诸葛令狐东方皇甫宇文慕容南宫诸葛司徒独孤公孙司空左丘闻人夏侯赫连端木'
    '王家国伟芳娜敏静丽强磊军洋勇艳杰娟涛明超秀霞平刚桂杰英华玉红玲建兰锋秀英俊杰欣怡'
    '宇轩浩然子涵子墨一诺梓涵晨曦煜宸雨桐梓萱语彤亦辰奕辰睿轩泽瑞沐瑶思源逸帆梦琪雨婷'
    '雪梅诗雅书瑶心悦可心佳怡思远志诚俊熙皓轩景行清扬若曦诗涵安然婉清晓彤紫涵晨阳嘉懿'
    '博文小明小红小刚雨晴清风星辰云舒长安知秋春晓江南青山子衿明月山川清和行之树宁乐安'
    '雅倩涵雅雯欣欣健斌宏承少景天佑正昊健阳逸昕昱烨煊祺祥蔚哲谦谨瑾瑜铭远嘉鸿怡然蕊'
    '丹琳琴洁莹晶倩佩珊慧婷芬燕蓉珍楠淼森恩航熠越婧瑛毓君皓宣霖锦鹏博达峰腾凯亮锦松'
    '南北东西金木水火土云海风雨春夏秋冬知行一二三四五六七八九十上下大小中元新仁义武德'
    '安成方圆山川江河湖海思齐千凡少羽展鹏世民梦露然卓筱聆聿昔芮泓颖棠源渊远志语以依'
    '涵允言初芷玥彬懿潇澜淇汐滨滨湘钰钦霏音航婕晓倪慕辛淑韵茜辰希赫盛魁洋彦卓秀纯'
    '欢凤龙然新越翔奕奎朗永昌克庆利生福运富贵立胜进守信乐诚育双同义江川友美月学过平'
)


def read_gnt(path):
    blob = path.read_bytes()
    cursor = 0
    while cursor < len(blob):
        size, label, w, h = struct.unpack_from('<I2sHH', blob, cursor)
        if not w or not h or size != 10 + w * h or cursor + size > len(blob):
            raise ValueError(f'Invalid GNT record in {path} at {cursor}')
        char = label.decode('gbk', errors='replace')
        pixels = np.frombuffer(blob, 'uint8', count=w * h, offset=cursor + 10).reshape(h, w)
        yield char, pixels
        cursor += size


def collect(root, split, target):
    bank = defaultdict(list)
    files = sorted((root / split).glob('*.gnt'))
    if not files:
        raise FileNotFoundError(f'No GNT files under {root / split}')
    for path in files:
        for char, pixels in read_gnt(path):
            if char not in target:
                continue
            ink = 255 - pixels
            points = cv2.findNonZero((ink > 35).astype('uint8'))
            if points is None:
                continue
            x, y, w, h = cv2.boundingRect(points)
            if w < 2 or h < 2:
                continue
            cropped = ink[y:y + h, x:x + w].copy()
            bank[char].append(cropped)
    return bank, [path.stem for path in files]


def compose(glyphs, rng, tight):
    source = np.zeros((58, 218), dtype='uint8')
    cursor = 14
    centers = []
    for glyph in glyphs:
        height = int(rng.integers(27, 39))
        width = int(np.clip(height * glyph.shape[1] / glyph.shape[0] * rng.uniform(.86, 1.13), 6, 44))
        scaled = cv2.resize(glyph, (width, height), interpolation=cv2.INTER_LINEAR)
        if rng.random() < .24:
            scaled = cv2.dilate(scaled, np.ones((2, 2), dtype='uint8'))
        top = (58 - height) // 2 + int(rng.integers(-5, 6))
        region = source[top:top + height, cursor:cursor + width]
        np.maximum(region, scaled, out=region)
        centers.append((cursor + width / 2, top + height / 2))
        gap = rng.integers(-4, 3) if tight else rng.integers(2, 10)
        cursor += width + int(gap)
    matrix = cv2.getRotationMatrix2D((109, 29), rng.uniform(-6, 6), 1)
    source = cv2.warpAffine(source, matrix, (218, 58))
    # Recover auxiliary character centers in the same coordinates as the packed line.
    x, y, w, h = cv2.boundingRect(cv2.findNonZero((source > 36).astype('uint8')))
    scale = min(32 / h, (WIDTH - 12) / w)
    scale_x = round(w * scale) / w
    columns = [int((6 + (matrix[0] @ [cx, cy, 1] - x) * scale_x + 2) / STRIDE) for cx, cy in centers]
    return fit_ink(source), np.clip(columns, 0, WIDTH // STRIDE - 1)


def pack(bank, alphabet, count, seed, path, hard_chars=''):
    rng = np.random.default_rng(seed)
    images = np.empty((count, HEIGHT, WIDTH), dtype='uint8')
    labels = np.zeros((count, 4), dtype='int16')
    columns = np.zeros_like(labels)
    lengths = rng.choice(np.array([2, 3, 4], dtype='int16'), size=count, p=[.40, .46, .14])
    tight = rng.random(count) < (.55 if hard_chars else .35)
    hard_ids = [alphabet.index(char) for char in hard_chars]
    for i, length in enumerate(lengths):
        ids = rng.integers(0, len(alphabet), size=length)
        if hard_ids and rng.random() < .20:
            ids[rng.integers(length)] = rng.choice(hard_ids)
        if rng.random() < (.16 if hard_chars else .055) and length >= 3:
            ids[-1] = ids[-2]
        glyphs = [bank[alphabet[index]][rng.integers(len(bank[alphabet[index]]))] for index in ids]
        images[i], columns[i, :length] = compose(glyphs, rng, tight[i])
        labels[i, :length] = ids + 1
    np.savez_compressed(path, images=images, labels=labels, columns=columns, lengths=lengths, tight=tight)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gnt', type=Path, default=Path('data/casia'))
    parser.add_argument('--out', type=Path, default=Path('data/prepared'))
    parser.add_argument('--extra', default='', help='在 CASIA HWDB1.1 范围内追加需要识别的汉字')
    parser.add_argument('--train', type=int, default=32000)
    parser.add_argument('--val', type=int, default=2600)
    parser.add_argument('--test', type=int, default=3000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    splits = ('train', 'val', 'test')
    target = set(VOCAB + args.extra)
    banks, writers = {}, {}
    for split in splits:
        banks[split], writers[split] = collect(args.gnt, split, target)
        print(f'{split}: {len(writers[split])} writers, {len(banks[split])} classes', flush=True)
    if len(set(sum(writers.values(), []))) != sum(map(len, writers.values())):
        raise ValueError('The writer splits overlap')
    alphabet = ''.join(sorted(set.intersection(*(set(bank) for bank in banks.values()))))
    if not alphabet or set(args.extra) - set(alphabet):
        raise ValueError(f'Uncovered requested characters: {set(args.extra) - set(alphabet)}')
    counts = {split: getattr(args, split) for split in splits}
    for idx, split in enumerate(splits):
        pack(banks[split], alphabet, counts[split], SEED + idx, args.out / (split + '.npz'))
        print(f'{split}: {counts[split]} sequences', flush=True)
    metadata = dict(alphabet=alphabet, writers=writers, sequences=counts, seed=SEED,
                    glyphs={split: sum(len(banks[split][char]) for char in alphabet) for split in splits})
    (args.out / 'dataset.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
