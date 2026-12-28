"""直接读 v2 压缩包。只接受已核验的版本。"""
import csv
import hashlib
import io
import zipfile
from pathlib import Path
from collections import defaultdict, Counter
from metrics import source


class Data:
    def __init__(self, path):
        with open(path, 'rb') as f:
            if hashlib.file_digest(f,'md5').hexdigest() != 'cb5f0fae16ed0824f964c35e7c91cd70':
                raise ValueError('需要完整的 FOR-wood v2 压缩包')
        self.archive = zipfile.ZipFile(path)
        self.files = {}
        for fold in ['train','test']:
            names = [n for n in self.archive.namelist() if '/'+fold+'/laz/' in n and n.endswith('.laz')]
            files = {Path(n).stem:n for n in names}
            assert len(files)==len(names)>0
            self.files[fold] = files
            print(fold, len(files), Counter(map(source,files)), flush=True)
        assert not self.files['train'].keys() & self.files['test'].keys()
        self.branches, self.stems = {}, {}
        for kind, result in [('branch',self.branches), ('stem',self.stems)]:
            name, = [n for n in self.archive.namelist() if n.endswith('/train/'+kind+'_references.csv')]
            groups = defaultdict(list)
            missing = Counter()
            for row in csv.DictReader(io.StringIO(self.archive.read(name).decode('utf-8-sig'))):
                k = row['TreeID']
                assert source(k)==row['source']
                if kind=='stem' and not row['D'].strip():
                    missing[source(k)] += 1
                    continue
                z = float(row['Z'])
                groups[k].append(z if kind=='branch' else (z,float(row['D'])))
            print(kind, "missing", missing, flush=True)
            result.update({k:sorted(v) for k,v in groups.items()})
            assert set(result)==set(self.files['train'])

    def cloud(self, fold, k):
        import laspy
        import numpy as np
        data = laspy.read(io.BytesIO(self.archive.read(self.files[fold][k])),laz_backend=laspy.LazBackend.Lazrs)
        a = data.xyz
        assert np.isfinite(a).all()
        a[:,:2] -= a[:,:2].mean(axis=0)
        return a
