"""Run offline recognition from an image or open the interactive desktop demo."""
import argparse
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageOps, ImageTk

from recognizer import CHECKPOINTS, DEFAULT_MODEL, MODEL_LABELS, VIEW_MODES, Predictor


BG, INK, ACCENT, MUTED = '#edf2ef', '#173228', '#17664b', '#51665d'
FONT = 'Microsoft YaHei UI'
DECODER_LABELS = {'greedy': 'CTC 逐帧贪心', 'beam': 'CTC 前缀束搜索', 'glyph': '束搜索 + 字形复核',
                  'surname': '姓名模式 · 姓氏先验'}


class DemoWindow:
    def __init__(self, root, predictor, checkpoints=None):
        self.root = root
        self.predictor = predictor
        self.input = None
        self.last_point = None
        self.preview = None
        self.processed = None
        root.title('中文手写签名识别')
        root.configure(bg=BG)
        root.resizable(False, False)
        header = tk.Frame(root, bg=BG)
        header.pack(fill='x', padx=26, pady=(22, 16))
        header.columnconfigure(0, weight=1)
        tk.Label(header, text='中文手写签名识别', font=(FONT, 23, 'bold'), bg=BG, fg=INK).grid(row=0, column=0, sticky='w')
        model_label = MODEL_LABELS[predictor.variant]
        tk.Label(header, text='本地推理', font=(FONT, 10), bg=BG, fg=MUTED).grid(row=1, column=0, sticky='w')
        if checkpoints:
            self.model_paths = {MODEL_LABELS[key]: path for key, path in checkpoints.items()}
            self.model_menu = ttk.Combobox(header, values=list(self.model_paths), width=34, state='readonly')
            self.model_menu.set(model_label)
            self.model_menu.bind('<<ComboboxSelected>>', self.switch_model)
            self.model_menu.grid(row=0, column=1, sticky='e', pady=(0, 4))
        else:
            tk.Label(header, text=model_label, font=(FONT, 11), bg=BG, fg=MUTED).grid(row=0, column=1, sticky='e')
        self.decoder_menu = ttk.Combobox(header, width=20, state='readonly')
        self.update_decoder_menu()
        self.decoder_menu.bind('<<ComboboxSelected>>', self.switch_decoder)
        self.decoder_menu.grid(row=1, column=1, sticky='e')
        self.multiview = tk.BooleanVar(value=predictor.views == 'vertical')
        ttk.Checkbutton(header, text='垂直三视图融合', variable=self.multiview,
                        command=self.switch_views).grid(row=1, column=0, sticky='w', padx=(88, 0))
        content = tk.Frame(root, bg=BG)
        content.pack(padx=26, fill='both')
        input_card = tk.Frame(content, bg='white', padx=16, pady=14)
        input_card.pack(side='left', fill='both')
        tk.Label(input_card, text='签名图像', font=(FONT, 13, 'bold'), bg='white', fg=INK).pack(anchor='w')
        tk.Label(input_card, text='上传照片，或在下方横向书写 2–4 个汉字', font=(FONT, 9), bg='white', fg=MUTED).pack(anchor='w')
        self.canvas = tk.Canvas(input_card, width=440, height=228, bg='#fbfdfc', highlightthickness=1,
                                highlightbackground='#cbd9d1', cursor='pencil')
        self.canvas.pack(pady=12)
        self.canvas.bind('<Button-1>', self.start_stroke)
        self.canvas.bind('<B1-Motion>', self.extend_stroke)
        row = tk.Frame(input_card, bg='white')
        row.pack(fill='x')
        self.button(row, '上传图片', self.upload).pack(side='left')
        self.button(row, '清空', self.clear).pack(side='left', padx=8)
        self.button(row, '开始识别', self.recognize, primary=True).pack(side='right')
        output_card = tk.Frame(content, bg=INK, padx=18, pady=14, width=300)
        output_card.pack(side='left', fill='both', padx=(14, 0))
        output_card.pack_propagate(False)
        tk.Label(output_card, text='识别文本', font=(FONT, 13, 'bold'), bg=INK, fg='white').pack(anchor='w')
        self.result = tk.Label(output_card, text='等待输入', font=(FONT, 25, 'bold'), bg=INK, fg='#e1f7e9',
                               wraplength=260, justify='left')
        self.result.pack(anchor='w', pady=(12, 4))
        self.timing = tk.Label(output_card, font=(FONT, 10), bg=INK, fg='#afcbbb')
        self.timing.pack(anchor='w')
        tk.Label(output_card, text='预处理图像', font=(FONT, 10), bg=INK, fg='#afcbbb').pack(anchor='w', pady=(24, 6))
        self.tensor = tk.Label(output_card, bg='#254238', fg='#d2e8db', width=252, height=60, compound='center')
        self.tensor.pack(anchor='w')
        self.status = tk.Label(root, text='', font=(FONT, 10), bg=BG, fg=MUTED)
        self.status.pack(anchor='w', padx=26, pady=(12, 18))
        self.clear()

    @staticmethod
    def button(parent, text, command, primary=False):
        return tk.Button(parent, text=text, command=command, font=(FONT, 10), relief='flat', cursor='hand2',
                         bg=ACCENT if primary else BG, fg='white' if primary else INK, padx=12, pady=5)

    def reset_result(self):
        self.result.configure(text='等待输入')
        self.timing.configure(text='')
        self.tensor.configure(image=self.empty_tensor, text='40 × 176')

    def switch_model(self, _event=None):
        label = self.model_menu.get()
        if label == MODEL_LABELS[self.predictor.variant]:
            return
        try:
            previous = self.predictor.decoder
            replacement = Predictor(self.model_paths[label], 'beam')
            if previous in replacement.decoders:
                replacement.set_decoder(previous)
            self.predictor = replacement
        except (OSError, RuntimeError, ValueError) as error:
            self.model_menu.set(MODEL_LABELS[self.predictor.variant])
            messagebox.showerror('无法载入模型', str(error))
            return
        self.reset_result()
        self.update_decoder_menu()
        self.multiview.set(self.predictor.views == 'vertical')
        self.status.configure(text=f'已切换到 {label}，点击「开始识别」。')

    def update_decoder_menu(self):
        self.decoder_menu.configure(values=[DECODER_LABELS[key] for key in self.predictor.decoders])
        self.decoder_menu.set(DECODER_LABELS[self.predictor.decoder])

    def switch_decoder(self, _event=None):
        label = self.decoder_menu.get()
        try:
            self.predictor.set_decoder(next(key for key, value in DECODER_LABELS.items() if value == label))
        except (OSError, RuntimeError, ValueError) as error:
            self.update_decoder_menu()
            messagebox.showerror('无法切换解码', str(error))
            return
        self.reset_result()
        self.status.configure(text=f'已切换到 {label}，点击「开始识别」。')

    def switch_views(self):
        self.predictor.views = 'vertical' if self.multiview.get() else 'single'
        self.reset_result()
        self.status.configure(text='已调整视觉视图，点击「开始识别」。')

    def clear(self):
        self.input = None
        self.strokes = Image.new('L', (440, 228), 255)
        self.canvas.delete('all')
        self.placeholder = self.canvas.create_text(220, 112, text='在这里书写签名', fill='#7f968a', font=(FONT, 12))
        self.empty_tensor = ImageTk.PhotoImage(Image.new('RGB', (252, 60), '#254238'))
        self.reset_result()
        self.status.configure(text='图像在本机处理，输出为模型识别的汉字序列。')

    def set_image(self, image):
        self.clear()
        self.input = ImageOps.exif_transpose(image).convert('RGBA')
        preview = ImageOps.contain(self.input, (436, 224))
        self.preview = ImageTk.PhotoImage(preview)
        self.canvas.delete('all')
        self.canvas.create_image(220, 114, image=self.preview)
        self.status.configure(text='已载入图像，点击「开始识别」。')

    def upload(self):
        path = filedialog.askopenfilename(filetypes=[('图片', '*.png *.jpg *.jpeg *.bmp *.webp'), ('所有文件', '*')])
        if path:
            try:
                with Image.open(path) as image:
                    self.set_image(image)
            except OSError as error:
                messagebox.showerror('无法读取图片', str(error))

    def start_stroke(self, event):
        if self.input is not None:
            self.clear()
        self.canvas.delete(self.placeholder)
        self.reset_result()
        x, y = event.x, event.y
        self.last_point = (x, y)
        bounds = (x - 3, y - 3, x + 3, y + 3)
        self.canvas.create_oval(bounds, fill=INK, outline='')
        ImageDraw.Draw(self.strokes).ellipse(bounds, fill=0)

    def extend_stroke(self, event):
        point = (max(0, min(439, event.x)), max(0, min(227, event.y)))
        self.canvas.create_line(*self.last_point, *point, width=6, fill=INK, capstyle='round')
        draw = ImageDraw.Draw(self.strokes)
        draw.line([self.last_point, point], fill=0, width=6)
        x, y = point
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=0)
        self.last_point = point

    def recognize(self):
        image = self.strokes if self.input is None else self.input
        try:
            text, ink, duration = self.predictor.predict(image)
        except (ValueError, OSError) as error:
            self.status.configure(text=str(error))
            return
        self.result.configure(text=text or '未识别到汉字')
        self.timing.configure(text=f'CPU 预处理与推理   {duration:.1f} ms')
        preview = Image.fromarray(255 - ink).resize((252, 57), Image.Resampling.NEAREST)
        self.processed = ImageTk.PhotoImage(preview)
        self.tensor.configure(image=self.processed, text='')
        self.status.configure(text=f'当前模型可识别 {len(self.predictor.alphabet)} 个汉字。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', nargs='?', type=Path)
    model = parser.add_mutually_exclusive_group()
    model.add_argument('--model', choices=CHECKPOINTS, default=DEFAULT_MODEL)
    model.add_argument('--checkpoint', type=Path)
    parser.add_argument('--decoder', choices=DECODER_LABELS)
    parser.add_argument('--views', choices=VIEW_MODES)
    parser.add_argument('--gui', action='store_true', help='带图启动窗口')
    args = parser.parse_args()
    predictor = Predictor(args.checkpoint or CHECKPOINTS[args.model], args.decoder, args.views)
    if args.image and not args.gui:
        with Image.open(args.image) as image:
            text, _, elapsed = predictor.predict(image)
        print(json.dumps(dict(text=text, time_ms=round(elapsed, 2)), ensure_ascii=False))
        return
    root = tk.Tk()
    checkpoints = {key: path for key, path in CHECKPOINTS.items() if path.is_file()} if args.checkpoint is None else None
    window = DemoWindow(root, predictor, checkpoints)
    if args.image:
        with Image.open(args.image) as image:
            window.set_image(image)
    root.mainloop()


if __name__ == '__main__':
    main()
