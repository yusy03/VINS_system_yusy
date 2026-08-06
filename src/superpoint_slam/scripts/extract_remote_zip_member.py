#!/usr/bin/env python3
"""Extract one member from a remote ZIP using HTTP Range requests."""

import argparse
import io
import os
from pathlib import Path
import time
import urllib.request
import zipfile


class HttpRangeReader(io.RawIOBase):
    def __init__(self, url, timeout=90, retries=5):
        self.url = url
        self.timeout = timeout
        self.retries = retries
        self.position = 0
        _, headers = self._request(0, 0)
        content_range = headers.get('Content-Range', '')
        if '/' not in content_range:
            raise RuntimeError('Server did not provide a Content-Range header')
        self.size = int(content_range.rsplit('/', 1)[1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_SET:
            self.position = offset
        elif whence == os.SEEK_CUR:
            self.position += offset
        elif whence == os.SEEK_END:
            self.position = self.size + offset
        else:
            raise ValueError(f'Unsupported whence: {whence}')
        if self.position < 0:
            raise ValueError('Negative seek position')
        return self.position

    def _request(self, start, end):
        last_error = None
        for attempt in range(self.retries):
            try:
                request = urllib.request.Request(
                    self.url,
                    headers={
                        'Range': f'bytes={start}-{end}',
                        'User-Agent': 'Mozilla/5.0',
                    },
                )
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = response.read()
                    headers = response.headers
                if headers.get('Content-Range') is None:
                    raise RuntimeError('Server ignored HTTP Range request')
                return data, headers
            except Exception as exc:
                last_error = exc
                if attempt + 1 < self.retries:
                    time.sleep(min(2 ** attempt, 10))
        raise RuntimeError(f'HTTP Range request failed: {last_error}')

    def read(self, size=-1):
        if self.position >= self.size:
            return b''
        if size is None or size < 0:
            size = self.size - self.position
        if size == 0:
            return b''
        end = min(self.size - 1, self.position + size - 1)
        data, _ = self._request(self.position, end)
        self.position += len(data)
        return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('url')
    parser.add_argument('member')
    parser.add_argument('output')
    args = parser.parse_args()

    output = Path(args.output).expanduser().resolve()
    temporary = output.with_suffix(output.suffix + '.partial')
    output.parent.mkdir(parents=True, exist_ok=True)

    remote = HttpRangeReader(args.url)
    with zipfile.ZipFile(remote) as archive:
        info = archive.getinfo(args.member)
        print(
            f'Extracting {info.filename}: '
            f'{info.file_size / (1024 ** 3):.2f} GiB'
        )
        written = 0
        last_report = -1
        with archive.open(info) as source, temporary.open('wb') as destination:
            while True:
                block = source.read(8 * 1024 * 1024)
                if not block:
                    break
                destination.write(block)
                written += len(block)
                percent = int(100 * written / info.file_size)
                if percent >= last_report + 5:
                    print(f'{percent}% ({written / (1024 ** 3):.2f} GiB)')
                    last_report = percent
    temporary.replace(output)
    print(f'Wrote {output}')


if __name__ == '__main__':
    main()
