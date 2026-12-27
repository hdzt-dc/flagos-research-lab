"""Package the browser-first development folder. Refuse to replace an existing file."""
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED


def build(dest):
    root=Path(__file__).resolve().parent.parent
    if root in Path(dest).resolve().parents:
        raise ValueError("Choose a destination outside the release directory")
    with ZipFile(dest,'x',compression=ZIP_DEFLATED,compresslevel=5) as bundle:
        for item in sorted(root.rglob('*')):
            if not item.is_file() or '__pycache__' in item.parts:
                continue
            if item.parent==root/'assets' and item.name!='FlagGems-5.4.0.zip':continue
            bundle.write(item,Path('FlagOS-Lab-Dev')/item.relative_to(root))


if __name__=='__main__':
    build(Path(sys.argv[1]))
