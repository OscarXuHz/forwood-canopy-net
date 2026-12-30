"""在包内构建原 V2 的两个 C++ 共享库。"""
from pathlib import Path
import os,subprocess
def main():
    here=Path(__file__).resolve().parent
    for name in ['spine','traces']:
        target=here/(name+'.so')
        if target.exists():raise FileExistsError(target)
        subprocess.run([os.environ.get('CXX','g++'),'-O3','-std=c++17','-fPIC','-shared',name+'.cpp','-o',name+'.so'],cwd=here,check=True)
if __name__=='__main__':main()
