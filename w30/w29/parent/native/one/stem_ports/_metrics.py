from bisect import bisect_left
from math import floor
SOURCES=("FI","NO","SE")
EPS=1e-9
def interpolate(profile, z):
    i = bisect_left(profile, (z,))
    for j in (i, i-1):
        if 0 <= j < len(profile) and abs(profile[j][0]-z) <= EPS:
            return profile[j][1]
    if i == 0 or i == len(profile):
        return None
    a, b = profile[i-1], profile[i]
    return a[1] + (b[1]-a[1])*(z-a[0])/(b[0]-a[0])

def grid(top):
    return [.6, 1.3, *range(2, floor(top+EPS)+1)]

def source(tree):
    return 'FI' if tree.isdigit() else 'NO' if tree.startswith('plot') else 'SE'

