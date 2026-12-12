"""dMAVE / csMAVE: density-based MAVE for the central subspace (Xia 2007).

Translation of the CRAN package ``MAVE`` (v1.3.11, Hang & Xia), method
``'csMAVE'``. Xia (2007, Ann. Statist. 35:2654-2690), "A constructive approach
to the estimation of dimension reduction directions". The package's C++ in
``refs/author_code/MAVE/MAVE/src/MAVEfast.cpp`` is MATLAB-Coder output of the
authors' MATLAB ``MAVEfast.m``; this module follows it step by step. Line
numbers below refer to ``MAVEfast.cpp`` (function ``MAVEfast``, lines 887-5127,
unless another function is named); R wrapper: ``R/MAVE.R`` (``mave`` /
``mave.compute``), C++ entry ``src/MAVEfast_R.cpp:MAVEfastCpp``.

Algorithm (``method='csmave'``; ``'csopg'`` shares every step except (5b))
----------------------------------------------------------------------------
0. R wrapper (``MAVE.R:mave.compute``): ``x <- scale(x)`` (sd with n-1);
   ``screen = ceiling(n/log n)`` by default (``mave``), ``screen <- min(p, screen)``,
   ``max.dim <- min(max.dim, p, screen)`` (default ``max.dim = 10``).
1. Screening (l. 1006-1027, ``dcorrVS`` l. 47-424): only if ``p > screen``;
   keep the ``screen`` columns with the largest distance correlation with y.
2. Whitening (l. 1063-1610): centre x; ``S = x'x/n + I/n^5``;
   ``ss = S^{-1/2}`` from ``eig`` with ``1/lambda >= n^5`` set to 0; ``x <- x ss``.
3. Response kernel (l. 1654-2640, cs methods only). For each column y_k:
   ``n_q = max(min(99, n), floor(n^0.6))``; ``q = unique(quantile(y_k,
   (1:n_q)/(n_q+1)))`` (MATLAB ``quantile``, ``quantile.cpp``/``prctile.cpp``);
   ``ky = 1{y_k < q_l}`` (n x |q|), column-centred; ``ky1 = ky - rowmean(ky)``,
   column-centred; ``KY = [KY, ky, ky1]``. Then ``C = KY'KY``
   (``|C| < 1e-16 -> 1e-16``), ``eig(C)``, eigenvalues ``|.|`` sorted
   descending, keep the first ``di`` with cumulative share >= 0.99;
   ``U = KY V``, ``s = sqrt(lambda)``, ``ky1 = U / s`` (whitened PC scores),
   ``ky2 = diag(s) V'``, ``ky = ky1 ky2`` (= projection of KY), ``DD = ky2 ky2'``.
4. Dimension schedule (l. 2665-2869): ``B = I_p``; ``SEQ = p:-1:1``; if
   ``p > 20``: ``SEQ = [floor(p 0.8^j) for j=0..50 if >= max_dim, max_dim:-1:1]``.
   For each ``ip`` in SEQ: ``m = min(floor(n/2), ip)``; number of sweeps
   ``K+1`` with ``K = 4`` (ip <= 10), ``1`` (10 < ip < 20), ``0`` (ip >= 20);
   ``B <- B[:, :ip]`` (warm start from the previous, larger ip).
5. One sweep (l. 2908-4810), with ``V = x B``:
   anchors ``J = unifD(V, max(min(100, n), floor(sqrt n)))`` (``unifD``
   l. 471-886: deterministic greedy partition of the rows into groups of
   ``k = floor(n/m)`` nearest neighbours, keep the group member closest to the
   group mean); bandwidth ``h = 1.2 mean(sd(V)) n^{-1/(m+4)}``, ``h2 = 2 h^2``;
   per anchor j: ``d_ij = ||V_i - V_j||^2`` (first m columns),
   ``bw_j = max(h2, d_(2m))`` (2m-th smallest), ``w_ij = exp(-d_ij / bw_j)``.
   (5a) OPG step (``csopg``, or any method while ``ip > 5``; l. 3108-3628):
        ``[c_j; a_j] = (X_j' W_j X_j + I/n)^{-1} X_j' W_j ky1`` with
        ``X_j = [x - x_j, 1]``; ``U = sum_j c_j DD c_j'``; ``B = top-ip eigvecs(U)``.
   (5b) MAVE step (``csmave`` with ``ip <= 5``; l. 3629-4790):
        local fit ``abi_j = (Z_j' W_j Z_j + I/n)^{-1} Z_j' W_j ky1 ky2`` with
        ``Z_j = [(x - x_j) B, 1]``  (rows 1..m: d_j, m x q; row m+1: a_j);
        then the weighted LS update of vec(B) given (a_j, d_j):
        ``dd = sum_j kron(d_j d_j', sum_i w_ij x_ij x_ij')``,
        ``dc_t = sum_j sum_i w_ij x_ij (ky_i - a_j)' d_j[t]``,
        ``vec(B~) = (dd + I/n)^{-1} dc``, ``U = B~ (sum_j d_j d_j') B~'``,
        ``B = top-ip eigvecs(U)``.
   After the sweeps, ``BB[:, :ip, ip] = B`` (l. 4811-4818).
6. Back-transform (l. 4890-5100): ``B <- ss BB[:, :, d]``, columns normalised
   (``norm + 1e-20``), rows put back at the screened indices; then the R wrapper
   divides row r by ``sd(x_r)`` and re-normalises the columns.

The whole procedure is deterministic (no random initialisation, anchors are
chosen deterministically), so ``seed`` is unused; outputs differ from the R
package only by floating-point rounding (LAPACK eig/solve vs MATLAB-Coder's).

Departures / options (all default to the package behaviour):
* ``method``: ``'csmave'`` (default) or ``'csopg'`` (KSIR / mean methods are
  not translated).
* ``max_dim``: package default 10. It changes the dimension schedule SEQ (and
  hence the estimate for every d), so parity with R needs the same value.
* ``screen``: ``None`` = ``ceil(n / log n)`` as in ``mave()``; ``False`` = no
  screening; an int = number of retained covariates.
* ``max_sweeps``: optional cap on the number of sweeps K+1 per ip (speed only;
  ``None`` = package schedule).
"""

import time

import numpy as np

DEFAULTS = dict(
    method="csmave",
    max_dim=10,
    screen=None,
    max_sweeps=None,
)

_VERSION = "dmave-1"


# ----------------------------------------------------------------------------
# helpers translated from the MATLAB-Coder library functions
# ----------------------------------------------------------------------------

def _round_half_away(u):
    """MATLAB ``round`` (prctile.cpp:rt_roundd_snf)."""
    return np.sign(u) * np.floor(np.abs(u) + 0.5)


def matlab_quantile(x, probs):
    """MATLAB ``quantile(x, probs)`` for a vector (quantile.cpp, prctile.cpp).

    With sorted x_(1..n): r = p n, i = round(r); x_(1) if i < 1, x_(n) if
    i >= n, else (0.5 - (r - i)) x_(i) + (0.5 + (r - i)) x_(i+1).
    """
    xs = np.sort(np.asarray(x, dtype=np.float64))
    xs = xs[~np.isnan(xs)]
    n = len(xs)
    probs = np.asarray(probs, dtype=np.float64)
    if n == 1:
        return np.full(probs.shape, xs[0])
    r = probs * n
    i = _round_half_away(r)
    out = np.empty_like(r)
    lo = i < 1
    hi = i >= n
    mid = ~(lo | hi)
    out[lo] = xs[0]
    out[hi] = xs[n - 1]
    im = i[mid].astype(int)
    f = r[mid] - im
    out[mid] = (0.5 - f) * xs[im - 1] + (0.5 + f) * xs[im]
    return out


def unifD(V, m):
    """Anchor selection (MAVEfast.cpp:unifD, l. 471-886), 0-based indices.

    Greedy: take the first remaining row, its k = floor(n/m) nearest remaining
    rows (stable sort, itself included) form a group; keep the group member
    closest to the group mean; drop the group; repeat while > 1 row remains.
    """
    V = np.asarray(V, dtype=np.float64)
    n = V.shape[0]
    m = np.floor(m)
    if np.ceil(n / m) == 1:
        return np.arange(n)
    k = int(np.floor(n / m))
    rem = np.arange(n)
    out = []
    while len(rem) > 1:
        Xr = V[rem]
        di = np.sum((Xr - Xr[0]) ** 2, axis=1)
        Ii = np.argsort(di, kind="stable")[:min(k, len(rem))]
        G = Xr[Ii]
        d2 = np.sum((G - G.mean(0)) ** 2, axis=1)
        out.append(rem[Ii[np.argsort(d2, kind="stable")[0]]])
        keep = np.ones(len(rem), dtype=bool)
        keep[Ii] = False
        rem = rem[keep]
    return np.asarray(out, dtype=int)


def dcorr_screen(X, Y):
    """Order of covariates by distance correlation with Y (``dcorrVS`` l. 47-424).

    Returns 0-based column indices sorted by decreasing dCor(X_r, Y).
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64).reshape(len(X), -1)

    def centred_dist(Z):
        sq = np.sum(Z ** 2, axis=1)
        D = sq[:, None] + sq[None, :] - 2.0 * Z @ Z.T
        D = np.sqrt(np.maximum(D, 0.0))
        return D - D.mean(0, keepdims=True) - D.mean(1, keepdims=True) + D.mean()

    b = centred_dist(Y)
    dcov_yy = np.sum(b * b)
    dc = np.empty(X.shape[1])
    for r in range(X.shape[1]):
        a = centred_dist(X[:, [r]])
        dc[r] = np.sqrt(np.sum(a * b) / np.sqrt(np.sum(a * a) * dcov_yy))
    return np.argsort(-dc, kind="stable")


def _top_eigvecs_desc(U, r):
    """Eigenvectors of the (symmetrised) matrix U for its r largest eigenvalues.

    MATLAB: ``[B, D] = eig(U); [~, I] = sort(real(diag(D)), 'descend');
    B = B(:, I(1:r))``. U is symmetric in exact arithmetic, so ``eigh``.
    """
    evals, evecs = np.linalg.eigh(0.5 * (U + U.T))
    order = np.argsort(-evals, kind="stable")
    return evecs[:, order[:r]]


def response_kernel(y):
    """Kernel transform of the response for cs methods (l. 1654-2640).

    Returns (ky, ky1, ky2, DD, info): ky1 (n x di) whitened principal scores of
    the centred indicator matrix KY, ky2 (di x q), ky = ky1 ky2, DD = ky2 ky2'.
    """
    y = np.asarray(y, dtype=np.float64).reshape(len(y), -1)
    n = y.shape[0]
    blocks = []
    for k in range(y.shape[1]):
        yk = y[:, k]
        nq = max(min(99, n), int(np.floor(n ** 0.6)))
        qx = np.unique(matlab_quantile(yk, np.arange(1, nq + 1) / (nq + 1.0)))
        ky = (yk[:, None] - qx[None, :] < 0).astype(np.float64)
        ky = ky - ky.mean(0, keepdims=True)
        ky1 = ky - ky.mean(1, keepdims=True)
        ky1 = ky1 - ky1.mean(0, keepdims=True)
        blocks += [ky, ky1]
    KY = np.hstack(blocks)
    C = KY.T @ KY
    C[np.abs(C) < 1e-16] = 1e-16
    evals, evecs = np.linalg.eigh(0.5 * (C + C.T))
    lam = np.abs(evals)
    order = np.argsort(-lam, kind="stable")
    lam = lam[order]
    evecs = evecs[:, order]
    cum = np.cumsum(lam) / np.sum(lam)
    di = int(np.argmax(cum >= 0.99)) + 1
    Vk = evecs[:, :di]
    s = np.sqrt(lam[:di])
    U = KY @ Vk
    ky1 = U / s[None, :]
    ky2 = s[:, None] * Vk.T
    ky = ky1 @ ky2
    DD = ky2 @ ky2.T
    return ky, ky1, ky2, DD, dict(n_quantile_cols=KY.shape[1], n_pc=di)


def dimension_schedule(p, max_dim):
    """SEQ of l. 2694-2869 (integers, possibly with repeats)."""
    if p > 20:
        Ip = (0.8 ** np.arange(51)) * p
        return [int(np.floor(v)) for v in Ip if v >= max_dim] + \
            list(range(int(max_dim), 0, -1))
    return list(range(int(p), 0, -1))


def _n_sweeps(ip):
    """K + 1 sweeps for dimension ip (l. 2885-2887)."""
    K = 4 * (ip <= 10) + 1 * ((ip < 20) and (ip > 10))
    return K + 1


# ----------------------------------------------------------------------------
# core
# ----------------------------------------------------------------------------

def _opg_step(x, V, B, anchors, m, h2, ky1, DD, ip):
    """(5a) l. 3108-3628. Returns new B (p x ip)."""
    n, p = x.shape
    U = np.zeros((p, p))
    X1 = np.ones((n, p + 1))
    reg = np.eye(p + 1) / n
    Vm = V[:, :m]
    for j in anchors:
        dist = np.sum((Vm - Vm[j]) ** 2, axis=1)
        bw = max(h2, np.sort(dist)[2 * m - 1])
        w = np.exp(-dist / bw)
        X1[:, :p] = x - x[j]
        Xw = X1 * w[:, None]
        abi = np.linalg.solve(Xw.T @ X1 + reg, Xw.T @ ky1)
        g = abi[:p]
        U += g @ DD @ g.T
    return _top_eigvecs_desc(U, ip)


def _mave_step(x, V, B, anchors, m, h2, ky, ky1, ky2, ip):
    """(5b) l. 3629-4790. Returns new B (p x ip)."""
    n, p = x.shape
    mp = m * p
    dd = np.zeros((mp, mp))
    dc = np.zeros(mp)
    Dm = np.zeros((m, m))
    reg = np.eye(B.shape[1] + 1) / n
    for j in anchors:
        xij = x - x[j]
        dist = np.sum((V - V[j]) ** 2, axis=1)
        bw = max(h2, np.sort(dist)[2 * m - 1])
        w = np.exp(-dist / bw)
        Z = np.hstack([xij @ B, np.ones((n, 1))])
        Zw = Z * w[:, None]
        abi = np.linalg.solve(Zw.T @ Z + reg, Zw.T @ ky1) @ ky2   # (ip+1, q)
        KYw = (xij * w[:, None]).T                                  # (p, n)
        Uj = KYw @ (ky - abi[m][None, :])                           # (p, q)
        xk = KYw @ xij                                              # (p, p)
        dc += (Uj @ abi[:m].T).T.reshape(-1)                        # block t = Uj d_j[t]'
        Dj = abi[:m] @ abi[:m].T
        dd += np.kron(Dj, xk)
        Dm += Dj
    dc = np.linalg.solve(dd + np.eye(mp) / n, dc)
    Bt = dc.reshape(m, p).T                                         # column-major reshape
    U = Bt @ Dm @ Bt.T
    return _top_eigvecs_desc(U, ip)


def dmave_path(X, y, max_dim=10, method="csmave", screen=None, max_sweeps=None,
               verbose=False):
    """Full csMAVE run as ``MAVE::mave.compute``; directions for d = 1..max_dim.

    Returns dict(dirs=[p x d arrays for d = 1..max_dim] (columns unit-norm, in
    the original X coordinates, as ``dr$dir[[d]]`` of the R package),
    idx (0-based retained covariates), seq, info).
    """
    method = method.lower()
    if method not in ("csmave", "csopg"):
        raise ValueError("method must be 'csmave' or 'csopg'")
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(len(X), -1)
    n, p0 = X.shape
    t0 = time.time()
    if screen is None:
        screen = int(np.ceil(n / np.log(n)))
    elif screen is False:
        screen = p0
    screen = int(min(p0, np.ceil(screen)))
    max_dim = int(min(max_dim, p0, screen))

    # R: x.scaled <- scale(x)
    sd = X.std(axis=0, ddof=1)
    x = (X - X.mean(0)) / sd

    # 1. screening
    if p0 > screen:
        sele = dcorr_screen(x, y)[:screen]
    else:
        sele = np.arange(p0)
    x = x[:, sele]
    p = x.shape[1]

    # 2. whitening
    x = x - x.mean(0)
    S = x.T @ x / n + np.eye(p) / n ** 5
    lam, Vs = np.linalg.eigh(0.5 * (S + S.T))
    inv = 1.0 / lam
    inv[inv >= n ** 5] = 0.0
    ss = (Vs * np.sqrt(inv)) @ Vs.T
    x = x @ ss

    # 3. response kernel
    ky, ky1, ky2, DD, kinfo = response_kernel(y)

    # 4-5. dimension schedule and sweeps
    BB = np.zeros((p, p, p))
    BB[:, :, p - 1] = np.eye(p)
    B = np.eye(p)
    seq = dimension_schedule(p, max_dim) if p > 1 else []
    n_anchor_target = max(min(100, n), int(np.floor(n ** 0.5)))
    n_sweeps_total = 0
    for ip in seq:
        m = int(min(np.floor(n / 2), ip))
        sweeps = _n_sweeps(ip)
        if max_sweeps is not None:
            sweeps = min(sweeps, int(max_sweeps))
        B = B[:, :ip]
        for _ in range(sweeps):
            V = x @ B
            anchors = unifD(V, n_anchor_target)
            h = 1.2 * np.mean(V.std(axis=0, ddof=1)) / n ** (1.0 / (m + 4.0))
            h2 = 2.0 * h * h
            if method == "csopg" or ip > 5:
                B = _opg_step(x, V, B, anchors, m, h2, ky1, DD, ip)
            else:
                B = _mave_step(x, V, B, anchors, m, h2, ky, ky1, ky2, ip)
            n_sweeps_total += 1
        BB[:, :ip, ip - 1] = B
        if verbose:
            print(f"  dmave ip={ip} sweeps={sweeps} t={time.time() - t0:.1f}s")

    # 6. back-transform
    dirs = []
    for d in range(1, max_dim + 1):
        Bd = ss @ BB[:, :max_dim, d - 1]
        Bd = Bd / (np.linalg.norm(Bd, axis=0, keepdims=True) + 1e-20)
        full = np.zeros((p0, max_dim))
        full[sele] = Bd
        Dd = full[:, :d] / sd[:, None]          # R: dir * (1/len)
        Dd = Dd / np.linalg.norm(Dd, axis=0, keepdims=True)
        dirs.append(Dd)
    info = dict(method=method, n=n, p=p0, screen=screen, max_dim=max_dim,
                seq=[int(s) for s in seq], n_sweeps=n_sweeps_total,
                n_anchor_target=n_anchor_target, runtime=time.time() - t0,
                version=_VERSION, **kinfo)
    return dict(dirs=dirs, idx=sele, seq=seq, info=info)


def dmave(X, y, dim, cfg=None, seed=0):
    """csMAVE estimate of a dim-dimensional central subspace.

    Returns B (p x dim) with orthonormal columns spanning the package's
    ``dr$dir[[dim]]`` (QR of that matrix). ``seed`` is unused (deterministic).
    """
    B, _ = _dmave_with_info(X, y, dim, cfg)
    return B


def _dmave_with_info(X, y, dim, cfg=None):
    c = dict(DEFAULTS)
    c.update(cfg or {})
    max_dim = max(int(dim), int(c["max_dim"]))
    res = dmave_path(X, y, max_dim=max_dim, method=c["method"],
                     screen=c["screen"], max_sweeps=c["max_sweeps"])
    d = min(int(dim), len(res["dirs"]))
    raw = res["dirs"][d - 1]
    Q = np.linalg.qr(raw)[0]
    info = dict(res["info"])
    info["n_selected"] = int(len(res["idx"]))
    return Q, info


def fit_dmave(V0, Y0, ctx=None, cfg=None, seed=0):
    """AMS estimator interface: dict(H = B B' (p x p), d = None, info).

    k = ctx['k'] (default 1); cfg overrides ``DEFAULTS`` (method, max_dim,
    screen, max_sweeps). The top-k eigenvectors of H are B.
    """
    k = int((ctx or {}).get("k", 1) or 1)
    t0 = time.time()
    B, info = _dmave_with_info(V0, Y0, k, cfg)
    H = B @ B.T
    info["runtime"] = time.time() - t0
    info["k"] = k
    return dict(H=0.5 * (H + H.T), d=None, info=info)
