from metrics import *

assert f1([1], [.95]) == f1([1], [1.05]) == 1
assert f1([1], [1.050001]) == 0
assert f1([1], [1, 1.051]) == 1
assert f1([1], [.949, 1]) == f1([1], [1, 1]) == 2/3
assert f1([1, 1.06], [1.04, 1.05]) == 1
r = {k:[1, 2] for k in ('01','plot1','a')}
p = {k:[1, 1.5] for k in r}
assert whorls(r,p,p)['macro'] == 0
assert whorls(r,{},p)['macro'] == -1
r = {'01':[(.6,.3),(2,.1)], 'plot1':[(1.3,.4)]}
a = stems(r, {'01':[(1.3,.2),(2,.1)]})['pooled']
assert a['heights']==4 and a['covered']==2 and abs(a['RMSE']-.25)<1e-9
print('OK')
