"""Create a deterministic arXiv source tarball without machine-specific metadata."""
import gzip
import io
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
buf = io.BytesIO()
with tarfile.open(mode='w', fileobj=buf, format=tarfile.USTAR_FORMAT) as archive:
    for filename in ['main.tex', 'cost.tex']:
        raw = (ROOT/filename).read_bytes()
        entry = tarfile.TarInfo(filename)
        entry.size = len(raw)
        entry.mode = 0o644
        archive.addfile(entry, io.BytesIO(raw))
with (ROOT/'source.tar.gz').open('wb') as f:
    with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as z:
        z.write(buf.getvalue())
