"""Package matching debug symbols and the host GDB dependencies; no runtime launch."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys


def build_id(path):
    text = subprocess.check_output(['readelf', '-n', str(path)], text=True, stderr=subprocess.DEVNULL, timeout=2)
    return re.search(r'Build ID: ([0-9a-f]+)', text).group(1)


def prepare(binary, bundle):
    bundle.mkdir(mode=0o755)  # Host parent remains private; container root has no DAC override.
    libs = bundle / 'lib'
    libs.mkdir()
    dependencies = subprocess.check_output(['ldd', '/usr/bin/gdb'], text=True)
    if 'not found' in dependencies:
        raise RuntimeError('missing GDB dependency')
    for source in re.findall(r'(/[^\s()]+)', dependencies):
        path = Path(source)
        if path.is_file():
            shutil.copy2(path, libs / path.name)
    shutil.copy2('/usr/bin/gdb', bundle / 'gdb')
    shutil.copytree('/usr/share/gdb', bundle / 'gdb-data')
    shutil.copy2(Path(__file__).resolve().parents[1] / 'six_live_gdb_capture.py', bundle / 'capture.py')
    shutil.copy2(Path(__file__).resolve().parents[1] / 'six_live_gdb_target.py', bundle / 'target.py')
    debug = bundle / 'viewer.debug'
    subprocess.run(['objcopy', '--only-keep-debug', str(binary), str(debug)], check=True)
    identity = build_id(binary)
    if identity != build_id(debug):
        raise RuntimeError('debug Build ID mismatch')
    symbol = bundle / 'symbols/.build-id' / identity[:2] / (identity[2:] + '.debug')
    symbol.parent.mkdir(parents=True)
    shutil.copy2(debug, symbol)
    debug.unlink()
    subprocess.run(['objcopy', '--strip-debug', str(binary)], check=True)
    manifest = dict(binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                    build_id=identity, debug_build_id=build_id(symbol),
                    symbol=str(symbol.relative_to(bundle)), diagnostic_only=True)
    manifest['debug_sha256'] = hashlib.sha256(symbol.read_bytes()).hexdigest()
    manifest['tool_hashes'] = {str(p.relative_to(bundle)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (bundle/'gdb', bundle/'capture.py', bundle/'target.py')}
    (bundle / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest))


if __name__ == '__main__':
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
