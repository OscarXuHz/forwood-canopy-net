"""在全新目录执行预测和归档，拒绝覆盖历史输出。"""
import os
import sys
import platform
import zipfile
import shutil
import json
import hashlib
import subprocess
import zlib
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ('baseline.py','calibrate.py','dataset.py','geometry.py','metrics.py','submission.py',
         'reproduce.py','test_metrics.py','requirements.txt','README.md','cylinder.py',
         'fit.py','sparse.py','shape.py','robust.py','predict.py','branches.py') + tuple('whorl_net/'+p.name for p in sorted((HERE/'whorl_net').glob('*.py')))
ENV = dict(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
           RAYON_NUM_THREADS='1',PYTHONHASHSEED='2026',PYTHONDONTWRITEBYTECODE='1')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main(archive,root):
    if not __debug__ or sys.version_info[:3] != (3,12,3):
        raise RuntimeError('请使用 Python 3.12.3，启用断言')
    root.mkdir()
    src = root/'source'
    src.mkdir()
    (src/'whorl_net').mkdir()
    for name in FILES:
        shutil.copyfile(HERE/name,src/name)
    deps = dict(line.split('==') for line in (src/'requirements.txt').read_text().splitlines())
    for pkg,v in deps.items():
        assert version(pkg)==v,(pkg,v,version(pkg))
    with zipfile.ZipFile(archive) as z:
        license_path, = [p for p in z.namelist() if p.endswith('/LICENSE.md')]
        license_bytes = z.read(license_path)
        license_hash = hashlib.sha256(license_bytes).hexdigest()
        print('license',license_path,license_hash,license_bytes.decode('utf-8-sig')[:180],flush=True)
    record = dict(input_sha256=sha(archive),input_md5='cb5f0fae16ed0824f964c35e7c91cd70',
                  license_path=license_path,license_sha256=license_hash,
                  source_sha256={n:sha(src/n) for n in FILES},dependencies=deps,
                  python=platform.python_version(),system=platform.system(),machine=platform.machine(),
                  zlib=zlib.ZLIB_RUNTIME_VERSION,seed=2026,environment=ENV,
                  config=dict(slice_step_m=.25,peak_bin_m=.01,penalties=dict(FI=.008,NO=.06,SE=.4),blur=dict(FI=.55,NO=1.7,SE=.78),
                              branch='wood3 tiny 14 epochs batch 10 CPU, NO fixed prior',training='official v2 train only'))
    def execute(script,*args):
        subprocess.run([sys.executable,'-B',str(src/script),*args],cwd=root,env={**os.environ,**ENV},check=True)
    execute('test_metrics.py')
    execute('predict.py',str(archive))
    for name in ('canopy_net.zip',):
        output = root/name
        with (root/(name+'.json')).open('x') as f:
            json.dump(dict(record,output=name,output_sha256=sha(output)),f,indent=2,sort_keys=True)
        output.chmod(0o444)
        (root/(name+'.json')).chmod(0o444)
    for path in src.rglob('*'):
        if path.is_file(): path.chmod(0o444)
    (src/'whorl_net').chmod(0o555)
    src.chmod(0o555)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
