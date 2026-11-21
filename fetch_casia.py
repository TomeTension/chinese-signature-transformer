"""Download a deterministic writer subset from the official CASIA HWDB1.1 ZIPs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import random
import zipfile
import zlib

import requests


BASE = 'https://nlpr.ia.ac.cn/databases/Download/Offline/CharData/'
SEED = 73


class RemoteZip(io.RawIOBase):
    def __init__(self, url, length):
        self.url = url
        self.length = length
        self.offset = 0

    def tell(self):
        return self.offset

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.offset = (0, self.offset, self.length)[whence] + offset
        return self.offset

    def read(self, size=-1):
        size = self.length - self.offset if size < 0 else min(size, self.length - self.offset)
        if not size:
            return b''
        start, end = self.offset, self.offset + size - 1
        for attempt in range(3):
            try:
                with requests.get(self.url, headers={'Range': f'bytes={start}-{end}'},
                                  timeout=(12, 45), stream=True) as response:
                    if response.status_code != 206:
                        raise IOError(f'服务器未返回 HTTP 206：{response.status_code}')
                    data = response.content
                    if len(data) != size:
                        raise IOError('下载长度与请求范围不符')
                self.offset += size
                return data
            except (requests.RequestException, IOError):
                if attempt == 2:
                    raise


def fetch(archive, counts, root, jobs, extra_train=0):
    url = BASE + archive
    response = requests.head(url, timeout=20)
    response.raise_for_status()
    length = int(response.headers['Content-Length'])
    with zipfile.ZipFile(RemoteZip(url, length)) as source:
        writers = sorted((info for info in source.infolist() if info.filename.lower().endswith('.gnt')),
                         key=lambda info: info.filename)
    selected = random.Random(SEED).sample(writers, sum(counts.values()))
    extra = random.Random(SEED + 1).sample([info for info in writers if info not in selected], extra_train)
    print(f'{archive}: {len(writers)} writers, selected {len(selected) + len(extra)}', flush=True)
    tasks = []
    for split, count in counts.items():
        directory = root / split
        directory.mkdir(parents=True, exist_ok=True)
        members = selected[:count] + (extra if split == 'train' else [])
        tasks.extend((directory, info) for info in members)
        selected = selected[count:]

    def download(task):
        directory, info = task
        path = directory / Path(info.filename).name
        if path.is_file() and path.stat().st_size == info.file_size:
            return
        remote = RemoteZip(url, length)
        remote.seek(info.header_offset)
        header = remote.read(30)
        name_size = int.from_bytes(header[26:28], 'little')
        extra_size = int.from_bytes(header[28:30], 'little')
        remote.seek(name_size + extra_size, 1)
        packed = remote.read(info.compress_size)
        if info.compress_type == zipfile.ZIP_DEFLATED:
            payload = zlib.decompress(packed, -15)
        elif info.compress_type == zipfile.ZIP_STORED:
            payload = packed
        else:
            raise ValueError(f'Unsupported compression: {info.compress_type}')
        if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
            raise IOError(f'ZIP integrity check failed for {info.filename}')
        partial = path.with_suffix('.part')
        partial.write_bytes(payload)
        partial.replace(path)
        print(f'{directory.name}/{path.name}', flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(download, tasks))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('data/casia'))
    parser.add_argument('--train-writers', type=int, default=24)
    parser.add_argument('--val-writers', type=int, default=6)
    parser.add_argument('--test-writers', type=int, default=8)
    parser.add_argument('--extra-train-writers', type=int, default=0)
    parser.add_argument('--part2-writers', type=int, default=0,
                        help='仅下载第二个训练归档的指定数量书写者到 train_extra')
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    if args.part2_writers:
        fetch('Gnt1.1TrainPart2.zip', {'train_extra': args.part2_writers}, args.out, args.jobs)
        raise SystemExit(0)
    fetch('Gnt1.1TrainPart1.zip', {'train': args.train_writers, 'val': args.val_writers}, args.out,
          args.jobs, args.extra_train_writers)
    fetch('Gnt1.1Test.zip', {'test': args.test_writers}, args.out, args.jobs)
