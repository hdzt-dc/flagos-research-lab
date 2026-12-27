"""Build release archives from the working tree without including local runtime data."""
import argparse
from io import BytesIO
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent.parent
DEVELOPER = 'assets/developer-source.zip'
RELEASE = ('FlagOS-Lab.cmd', 'README.md', 'README-DEV.md', 'preview.html',
           'assets/FlagGems-5.4.0.zip', 'assets/README.md', 'assets/STORAGE.md', 'assets/SYNC.md')


def sources():
    if (ROOT / '.git').exists():
        listing = subprocess.check_output(
            ['git', 'ls-files', '-z', '--', 'src'], cwd=ROOT)
        paths = [ROOT / name.decode() for name in listing.split(b'\0') if name]
    else:
        paths = [p for p in (ROOT / 'src').rglob('*') if p.is_file()
                 and '__pycache__' not in p.parts]
    if not paths or any(p.is_symlink() or not p.resolve().is_relative_to(ROOT / 'src') for p in paths):
        raise ValueError('Invalid source tree')
    return {p.relative_to(ROOT / 'src').as_posix(): p.read_bytes() for p in sorted(paths)}


def archive(files):
    buffer = BytesIO()
    with ZipFile(buffer, 'w') as bundle:
        for name, data in sorted(files.items()):
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            bundle.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=6)
    return buffer.getvalue()


def verify(data, files):
    with ZipFile(BytesIO(data)) as bundle:
        if sorted(bundle.namelist()) != sorted(files) or any(
                bundle.read(name) != content for name, content in files.items()):
            raise ValueError('Archive differs from source. Run --update-source first.')


def build(dest):
    dest = Path(dest).resolve()
    if ROOT in dest.parents or dest.suffix.lower() != '.zip':
        raise ValueError('Choose a new ZIP outside the release directory')
    src = sources()
    files = {name: (ROOT / name).read_bytes() for name in (*RELEASE, DEVELOPER)}
    verify(files[DEVELOPER], src)
    files.update({'src/' + name: data for name, data in src.items()})
    data = archive(files)
    verify(data, files)
    with dest.open('xb') as output:
        output.write(data)


def update_source():
    src = sources()
    data = archive(src)
    verify(data, src)
    target = ROOT / DEVELOPER
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        tmp = Path(folder) / target.name
        tmp.write_bytes(data)
        tmp.replace(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--update-source', action='store_true')
    action.add_argument('destination', nargs='?')
    args = parser.parse_args()
    if args.update_source:
        update_source()
    else:
        build(args.destination)
