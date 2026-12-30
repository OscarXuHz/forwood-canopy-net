"""单树推理。只收同树的 C3 和几何量，不访问任何文件、标签、来源、树号或分组。"""
import numpy as np

SPANS = (1, 2, 4, 8)
VERSION = 's3-cross-fitted-contrasts-v1'


def clip(x, limit=2.5):
    return np.clip(x, -limit, limit)


def bridge(z):
    """非等距内点与两侧线性内插之差，首尾没有三点约束。"""
    h = np.diff(z)
    f = h[:-1] / (h[:-1] + h[1:])
    I = np.eye(len(z))
    return I[1:-1] - (1-f[:, None])*I[:-2] - f[:, None]*I[2:]


def signals(curve, geom, track):
    stem, counts, height, _ = geom
    all_z, all_y = np.asarray(curve, float).T
    assert np.array_equal(all_z, np.asarray(stem)[:, 0])
    assert np.isfinite(all_y).all() and min(all_y) >= 0 and (np.diff(all_z) > 0).all()
    use = all_z < height
    z, y = all_z[use], 1000*all_y[use]
    n = len(z)
    if n < 4:
        return None
    t = z / height
    dbc = np.clip((height-z)/(height-1.3), .002, 1.1)**.68
    low = (z >= 1.3) & (z <= max(1.3, min(6., .33*height)))
    db = float(np.clip(np.median(y[low]/dbc[low]), 35., 850.))
    trend = db*dbc
    h, r, obs, q, npts, inside, ok, _, tilt = np.asarray(track, float).T
    # 圆柱量测在短窗内按原几何质量加权。缺支撑时仅保留几何轨迹。
    dz = z[:, None] - h[None, :]
    K = np.exp(-.5*(dz/.38)**2)
    K /= K.sum(1, keepdims=True)
    W = K*(ok*np.clip(q, 0., 1.))
    support = W.sum(1)
    tracked = np.interp(z, h, r)*2000
    raw = 2000*np.where(ok > 0, obs, r)
    raw = raw[None, :] - dz*(9 + 12*np.exp(-z[:, None]/1.3))
    W = W/(1+((raw-tracked[:, None])/22)**2)
    measured = ((W*raw).sum(1) + .04*tracked)/(W.sum(1)+.04)
    circle = np.asarray(stem)[use, 1]*1000
    clutter = K @ np.clip(inside/(npts+5.), 0., 1.)
    direction = K @ np.clip(tilt/.10, 0., 2.)
    a = np.arange(counts.shape[1])*.01
    # 只用高度计数，整树稀疏程度连续进入同一套回归。
    density = np.log1p(np.array([counts[0, abs(a-x) < .5].sum() for x in z]))
    baseline = float(np.median(density[low]))
    dense = float(clip((baseline-6.)/3., 1.5))
    noise = np.abs(measured-circle)
    qloc = np.clip(support/.75, 0., 1.)
    gap = clip((measured-y)/18.)
    other = clip((circle-y)/23.)
    rel = (t-.5)*2
    root = np.exp(-(z-.6)/1.15)
    tip = np.clip((t-.55)/.4, 0., 1.)
    one = np.ones(n)
    J = bridge(z)
    JY = J@y
    jitter = np.r_[0., JY, 0.]
    # 学习真实曲率时用这五个固定区间。边界只由本树层位决定。
    band = np.select([z < 2., z <= 3., t <= .55, t < .8], [0, 1, 2, 3], default=4)[1:-1]
    A = np.column_stack([one, rel, tip, root, (z < 1.)*1., dense*one, qloc,
                         qloc*rel, clutter, np.minimum(noise/20., 2.),
                         abs(gap), abs(jitter)/7, (density-baseline)/3., direction,
                         abs(other), one*(db/height-11.)/4., one*(height-25.)/6.])
    A = clip(A)
    dev = clip((y-trend)/25.)
    size = clip((db-280.)/90., 2.)
    slender = clip((db/height-11.)/3.5, 2.)
    # 长短波形状以 C3 作为绝对水平。下段真实根胀不对称，以独立特征表示。
    dist = z[:, None]-z[None, :]
    local = []
    for width in (1.25, 2.8):
        L = np.exp(-.5*(dist/width)**2)
        v = y-trend
        local.append(clip((v-L@v/L.sum(1))/(4*width)))
    B = clip(np.column_stack([
        rel, rel**2, tip, root, size*root*.6, slender*rel*.6, slender*tip*.6,
        (height-25.)/7.*tip*.6, (z < 1.)*.65, qloc, qloc*rel,
        (density-baseline)/3., clutter, direction*.4, dev, dev*tip, dev*qloc,
        gap*.55, gap*qloc, other*.5, other*qloc*.45,
        clip(jitter/7)*.7, *local, local[1]*qloc, local[1]*tip
    ]))
    lo = np.concatenate([np.arange(max(0, n-s)) for s in SPANS])
    hi = np.concatenate([np.arange(s, n) for s in SPANS])
    D = np.eye(n)[hi] - np.eye(n)[lo]
    length = z[hi]-z[lo]
    mean_rel = .5*(rel[lo]+rel[hi])
    mean_q = .5*(qloc[lo]+qloc[hi])
    # 直接对跨层差学习偏差。用实际米距处理 0.6、1.3、2 m 三个非等距点。
    short = 1./np.sqrt(length)
    excess = clip((D@(y-trend))/(7*np.sqrt(length)))
    start = (z[lo] < 1.5)*1.
    X = clip(np.column_stack([
        B[hi]-B[lo], excess, excess*mean_q, excess*mean_rel,
        excess*start, excess*dense*.65, excess*short, excess*np.abs(excess)*.4,
        (length/4.)*.55, (length/4.)*dense*.35, start*.4,
        np.minimum(0., D@y+3.)/(12*length)*.45,
        np.maximum(0., D@y)/4., (D@qloc)*mean_rel
    ]))
    assert np.isfinite(A).all() and np.isfinite(X).all() and np.isfinite(y).all()
    return dict(z=z, y=y, A=A, X=X, J=J, JY=JY, band=band, D=D, lo=lo, hi=hi,
                length=length, support=support)


def solve(m, a):
    assert m['version'] == VERSION
    y, X, A, J, D = (a[k] for k in ['y','X','A','J','D'])
    n = len(y)
    # 适度向 7 mm 收缩折内估计。层误差尺度用于相对精度，不作置信区间。
    sigma = np.clip(1.05*(A@np.array(m['abs_error'])) + 1.4, 3.2, 19.)
    desired = np.clip(X@np.array(m['edge']), -16., 16.)
    mu, spread = np.array(m['curvature'])[a['band']].T
    innovation = a['JY']-mu
    jump = np.ones(n)
    jump[1:-1] = 1./(1.+(innovation/(4.+2.4*spread))**2)
    first = jump/sigma**2
    # 边共享端点，固定折减每条边的权重。真实曲率分布允许底段快速变细。
    edge_precision = .39/(4.3+1.85*np.sqrt(a['length']))**2
    curvature_precision = .072/(spread**2+1.5**2)
    M = (D.T*edge_precision)@D + (J.T*curvature_precision)@J
    rhs = D.T@(edge_precision*desired) - J.T@(curvature_precision*innovation)
    delta = np.zeros(n)
    for _ in range(4):
        w = first/np.sqrt(1+(delta/(2.*sigma+1.5))**2)
        delta = np.linalg.solve(M+np.diag(w), rhs)
    assert np.isfinite(delta).all() and (w > 0).all()
    final = np.maximum(0., y+np.clip(delta, -13., 13.))
    return final, dict(sigma_mm=sigma, support=a['support'], jump_weight=jump,
                       precision=w, delta_mm=final-y, raw_delta_mm=delta)


def predict(curve, geom, track, model, diagnostics=False):
    """输入 C3 完整 (z_m,diameter_m) 表、v4 的 R 与 T、锁定的 S3 参数。"""
    a = signals(curve, geom, track)
    out = [[float(z),float(d)] for z,d in curve]
    state = {}
    if a is not None:
        y, state = solve(model, a)
        for i,v in enumerate(y):
            out[i][1] = float(f'{v/1000:.7f}')
    return (out,state) if diagnostics else out
