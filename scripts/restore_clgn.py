"""Restore only the CLGN files pinned in models/clgn/checkpoints.json."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / 'models/clgn'
ENDPOINT = 'https://api.github.com/repos/thvien-vo/lsi2027-cnn-zero7/git/blobs/'


def verify(data, meta, name):
    if len(data) != meta['bytes'] or sha256(data).hexdigest() != meta['sha256']:
        raise ValueError(f'{name} failed the expected size or SHA-256 check')
    return data


def download(meta, name):
    oid = meta['blob']
    if not re.fullmatch('[0-9a-f]{40}', oid):
        raise ValueError('invalid blob reference')
    req = Request(ENDPOINT + oid, headers={'Accept': 'application/vnd.github.raw+json',
                                         'User-Agent': 'zero7-clgn-restore'})
    try:
        with urlopen(req, timeout=60) as response:
            data = response.read(meta['bytes'] + 1)
    except OSError as exc:
        raise ValueError(f'{name}: {exc}. Use --archive with the team ZIP instead.') from exc
    return verify(data, meta, name)


def restore(args):
    entries = json.loads((STORE / 'checkpoints.json').read_text(encoding='utf8'))
    if not entries or not isinstance(entries, dict):
        raise ValueError('no checkpoint entries')
    if args.baseline:
        name = 'models/clgn/b0_ep181/checkpoint.pt'
        entries = {name: entries[name]}
    missing = {}
    for name, meta in entries.items():
        path = ROOT / name
        if (not re.fullmatch(r'models/clgn/(?:[a-zA-Z0-9_-]+/){1,2}checkpoint\.pt', name)
                or STORE not in path.resolve().parents or path.is_symlink()):
            raise ValueError(f'unsafe path: {name}')
        if path.exists():
            if path.stat().st_size != meta['bytes']:
                raise ValueError(f'{name} already exists with a different size. Move it aside first.')
            verify(path.read_bytes(), meta, name)
        else:
            missing[name] = meta
    if args.check and missing:
        raise ValueError('missing files: ' + ', '.join(missing) + '. Use --archive or --download.')
    # Validate the whole requested set before writing any file. Never extract arbitrary ZIP paths.
    payload = {}
    if missing and args.archive:
        with ZipFile(args.archive) as z:
            paths = z.namelist()
            for name, meta in missing.items():
                if paths.count(name) != 1 or z.getinfo(name).file_size != meta['bytes']:
                    raise ValueError(f'missing, duplicate or wrong-sized ZIP entry: {name}')
                payload[name] = verify(z.read(name), meta, name)
    elif args.download:
        for name, meta in missing.items():
            payload[name] = download(meta, name)
    for name, content in payload.items():
        target = ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as fh:
            fh.write(content)
        verify(target.read_bytes(), entries[name], name)
        print('RESTORED', name)
    print(f'CHECKPOINTS_OK {len(entries)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument('--archive', type=Path, help='path to ZERO7_CLGN_checkpoints.zip')
    sources.add_argument('--download', action='store_true', help='try the GitHub object cache while available')
    sources.add_argument('--check', action='store_true', help='verify installed files without writing or downloading')
    parser.add_argument('--baseline', action='store_true', help='only the k=16 model')
    try:
        restore(parser.parse_args())
    except (OSError, BadZipFile, ValueError, KeyError, RuntimeError) as exc:
        sys.exit(f'CLGN restore failed: {exc}')
