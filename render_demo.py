"""Render a local video showing each stage of one real inference run."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from recognizer import CHECKPOINTS, DEFAULT_MODEL, MODEL_LABELS, VIEW_MODES, Predictor


BG, DARK, GREEN, MUTED = '#eef3ef', '#172f27', '#17664b', '#51685d'
RESOLUTION = (1280, 720)


def render(source, processed, outputs, expected, stage, font_path):
    frame = Image.new('RGB', RESOLUTION, BG)
    draw = ImageDraw.Draw(frame)

    def label(x, y, content, size, fill=DARK):
        draw.text((x, y), content, font=ImageFont.truetype(str(font_path), size), fill=fill, anchor='lt')

    draw.rectangle((0, 0, 1279, 151), fill=DARK)
    label(56, 33, '中文手写签名识别', 50, 'white')
    models = '  /  '.join(MODEL_LABELS[variant] for variant, _, _, _, _ in outputs)
    label(58, 101, f'深度学习实践  /  {models}', 24, '#c5ddce')

    stages = ('读取本人手写签名', '裁切与笔迹归一化', '模型推理输出')
    for i, item in enumerate(stages, 1):
        x = 56 + (i - 1) * 398
        active = i == stage
        draw.rounded_rectangle((x, 179, x + 22, 201), radius=5, fill=GREEN if active else '#b7c9be')
        label(x + 34, 176, item, 24, GREEN if active else MUTED)

    draw.rounded_rectangle((56, 226, 505, 646), radius=18, fill='white')
    label(82, 248, '输入照片', 27)
    photo = ImageOps.contain(source, (397, 320), Image.Resampling.LANCZOS)
    frame.paste(photo, (56 + (449 - photo.width) // 2, 295 + (322 - photo.height) // 2))
    draw.rounded_rectangle((530, 226, 1224, 646), radius=18, fill='white')
    label(558, 248, '模型输入   40 × 176', 27)
    draw.rounded_rectangle((558, 298, 1196, 444), radius=10, fill='#edf3ef')
    if stage >= 2:
        view = Image.fromarray(255 - processed).resize((616, 140), Image.Resampling.NEAREST).convert('RGB')
        frame.paste(view, (570, 301))
    else:
        label(585, 352, '已读取图像', 27, MUTED)

    if stage >= 3 and len(outputs) == 2:
        for x, (variant, prediction, elapsed, _, _) in zip((558, 818), outputs):
            name = MODEL_LABELS[variant].removesuffix(' + CTC')
            label(x, 470, name, 20, GREEN)
            label(x, 510, prediction or '空串', 36)
            label(x, 583, f'CPU   {elapsed:.1f} ms', 18, MUTED)
        if expected:
            label(1070, 470, '人工标注', 20, MUTED)
            label(1070, 510, expected, 36)
    elif stage >= 3:
        _, prediction, elapsed, _, _ = outputs[0]
        label(558, 465, '识别结果', 23, GREEN)
        label(558, 501, prediction or '未识别到汉字', 55)
        label(558, 584, f'CPU 预处理与推理   {elapsed:.1f} ms', 20, MUTED)
        if expected:
            label(929, 471, '人工标注', 23, MUTED)
            label(929, 515, expected, 34)
            label(929, 584, '与标注一致' if expected == prediction else '与标注有差异', 22, GREEN)
    else:
        label(558, 486, '预处理：去背景阴影、裁切、等比缩放' if stage == 2 else '读取原始 JPEG 签名照片', 25, MUTED)

    methods = {'beam': 'CTC 前缀束搜索', 'greedy': 'CTC 逐帧贪心', 'glyph': 'CTC 束搜索 + 字形复核',
               'surname': 'CTC 束搜索 + 姓氏先验 + 字形复核'}
    modes = [methods[decoder] + (' + 三视图' if views == 'vertical' else '')
             for _, _, _, decoder, views in outputs]
    method = modes[0]
    if len(modes) == 2 and modes[1] != method:
        method = f'左侧 {method}    /    右侧 {modes[1]}'
    label(56, 668, method, 19, MUTED)
    return frame


def make_video(image, checkpoint, target, expected, font, poster, comparison=None, decoder=None,
               comparison_decoder=None, views=None, comparison_views=None):
    predictor = Predictor(checkpoint, decoder, views)
    with Image.open(image) as opened:
        source = ImageOps.exif_transpose(opened).convert('RGB')
        prediction, tensor, elapsed = predictor.predict(source)
    outcomes = [(predictor.variant, prediction, elapsed, predictor.decoder, predictor.views)]
    result = dict(prediction=prediction, expected=expected, time_ms=round(elapsed, 2), duration_s=20,
                  decoder=predictor.decoder, views=predictor.views)
    if comparison:
        other = Predictor(comparison, comparison_decoder, comparison_views)
        other_text, _, other_time = other.predict(source)
        outcomes.append((other.variant, other_text, other_time, other.decoder, other.views))
        result['comparison'] = dict(model=other.variant, prediction=other_text, time_ms=round(other_time, 2),
                                    decoder=other.decoder, views=other.views)
    frames = [render(source, tensor, outcomes, expected, stage, font) for stage in (1, 2, 3)]
    target.parent.mkdir(parents=True, exist_ok=True)
    # Use an ASCII filename in the encoder, then move the result to its final name.
    with TemporaryDirectory(dir=target.parent) as temp:
        intermediate = Path(temp) / 'signature.mp4'
        writer = cv2.VideoWriter(str(intermediate), cv2.VideoWriter_fourcc(*'mp4v'), 24, RESOLUTION)
        if not writer.isOpened():
            raise RuntimeError('无法打开 MP4 编码器。')
        try:
            for frame, duration in zip(frames, (5, 5, 10)):
                bgr = cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR)
                for _ in range(24 * duration):
                    writer.write(bgr)
        finally:
            writer.release()
        intermediate.replace(target)
    if poster:
        frames[-1].save(poster)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--expected', default='')
    model = parser.add_mutually_exclusive_group()
    model.add_argument('--model', choices=CHECKPOINTS, default=DEFAULT_MODEL)
    model.add_argument('--checkpoint', type=Path)
    parser.add_argument('--compare', choices=CHECKPOINTS, help='同一张图再运行一个模型并并排显示结果')
    parser.add_argument('--decoder', choices=('greedy', 'beam', 'glyph', 'surname'))
    parser.add_argument('--compare-decoder', choices=('greedy', 'beam', 'glyph', 'surname'))
    parser.add_argument('--views', choices=VIEW_MODES)
    parser.add_argument('--compare-views', choices=VIEW_MODES)
    parser.add_argument('--font', type=Path, default=Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts/msyh.ttc')
    parser.add_argument('--poster', type=Path)
    args = parser.parse_args()
    make_video(args.image, args.checkpoint or CHECKPOINTS[args.model], args.output, args.expected, args.font,
               args.poster, CHECKPOINTS[args.compare] if args.compare else None, args.decoder, args.compare_decoder,
               args.views, args.compare_views)
