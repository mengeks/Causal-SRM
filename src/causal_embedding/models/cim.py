"""Covariate information matrix (CIM) for sufficient dimension reduction.

Translation of Yao, Nandy, Lindsay & Chiaromonte (2019, JASA 114:1752-1764),
"Covariate Information Matrix for Sufficient Dimension Reduction". The authors'
MATLAB code is only available "upon request" (paper p. 1763), so this follows
the paper text (``refs/papers/2019-Yao-etal-CIM.txt``; equation numbers below
are the paper's) and the f^2 method of Hui & Lindsay (2010) that it uses.

Method (paper Sec. 3)
---------------------
* DIM of a density f, eq. (1):  J_f = int grad f grad f' / f.
* CIM, eqs. (4)-(5):  C_X = E[F_X],  F_x = int grad_x log f(y|x) (.)' f(y|x) dy.
* Prop. 3.4:  C_X = J_{X|Y} - J_X,  with J_{X|Y} = int J_{X|Y=y} f(y) dy, eq. (6),
  or, for a discrete / sliced response, J_{X|Y} = sum_l pi_l J_{X|Y=y_l}, eq. (7).
* f^2 surrogate (Sec. 3.5, "Estimation of J_X"): J_f is replaced by the DIM of
  f^(2) = f^2 / int f^2, i.e.
        J_2(f) = 4 int grad f grad f' / int f^2.
  For a Gaussian KDE  f(x) = n^-1 sum_i phi_p(x - x_i; 0, S)  (S = H^2 in the
  paper's notation) this has the closed form derived below.
* Slicing (Sec. 3.5, "Estimation of J_{X|Y}"): a continuous Y is cut into L
  equal-frequency slices (pi_l ~ 1/L; the paper uses L = 5 in Table 1 and
  recommends L = 3-5); a discrete Y with at most L levels uses its levels.
* Bandwidth (Sec. 3.5, "Tuning parameters"): Bowman & Foster (1993) rule
  H = (4/(p+2))^{1/(p+4)} Sigma_X^{1/2} n^{-1/(p+4)} (the paper prints
  "n^{-1/p+4}"; the normal-reference rule is n^{-1/(p+4)}).
* Standardization (Props. 3.2-3.3): with Z = Sigma^{-1/2}(X - mean),
  C_Z = Sigma^{1/2} C_X Sigma^{1/2}; the SDR directions in X coordinates are
  G = Sigma^{-1/2} Gamma_Z (Gamma_Z = eigenvectors of C_Z, eigenvalues in
  decreasing order), equivalently the right eigenvectors of C_X Sigma_X.

Closed form of J_2 for a Gaussian KDE (Hui & Lindsay 2010 f^2 method; the
paper defers it to its Supplement Sec. 4, which is not in refs/, so it is
re-derived here).  Let phi_i(x) = phi_p(x; x_i, S), delta_ij = x_i - x_j.
  (a) phi_i(x) phi_j(x) = phi_p(delta_ij; 0, 2S) * phi_p(x; m_ij, S/2),
      m_ij = (x_i + x_j)/2.
  (b) int f^2 = n^-2 sum_ij w_ij,  w_ij := phi_p(delta_ij; 0, 2S).
  (c) grad phi_i(x) = -S^-1 (x - x_i) phi_i(x), and under x ~ N(m_ij, S/2)
      E[(x - x_i)(x - x_j)'] = S/2 - delta_ij delta_ij'/4, so
      int grad f grad f' = n^-2 sum_ij w_ij S^-1 (S/2 - delta_ij delta_ij'/4) S^-1.
  (d) Hence, with the normalizing constants of w_ij cancelling,
        J_2(f) = 2 S^-1 - S^-1 M S^-1,
        M = sum_ij w_ij delta_ij delta_ij' / sum_ij w_ij,
        w_ij  propto  exp(-delta_ij' S^-1 delta_ij / 4)   (w_ii = 1, delta_ii = 0).
      Check: n = 1 gives 2 S^-1, the Fisher information of N(x_1, S/2) = f^2/int f^2.
  Computation: sum_ij w_ij delta delta' = 2 X'(D - W)X (graph Laplacian of W,
  D = diag of row sums, diagonal of W excluded), so the cost is O(n^2 p + n p^2)
  time and O(chunk * n + n p) memory. The weights are handled in log scale
  (shifted by their maximum) so that they do not underflow in high dimension.

CIM estimator in standardized coordinates Z (Sigma_Z = I):
  C_Z = sum_l pi_l J_2(p_l; S_l) - J_2(p; S),
  S   = h(n)^2 I,  S_l = h(n_l)^2 Sigma_l,  h(m) = (4/(p+2))^{1/(p+4)} m^{-1/(p+4)},
  pi_l = n_l / n.  The paper gives one rule H = c Sigma_X^{1/2} n^{-1/(p+4)}
  and says the f^2 method is "applied only to X observations with Y = y_j";
  it does not say which Sigma and n enter the slice bandwidth. Default
  (``slice_bandwidth='slice_cov'``): the rule applied literally to the slice
  sample (its own covariance Sigma_l and size n_l). Alternative 'pooled':
  Sigma_l = I (pooled), n_l. The default reproduces the paper's Table 1 CIM
  numbers (model (2) Ind. n=400: 0.985 vs paper 0.984; model (5): 0.958 vs
  0.957; model (8) sigma=3: 0.937 vs 0.924, 100 reps); 'pooled' gives
  0.931 / 0.787 / 0.629, so 'slice_cov' is taken to be the authors' choice.
  Isotropic terms (2/h^2 I of the marginal KDE; also the slice terms under
  'pooled') sum to c0 I, which shifts every eigenvalue by the same constant and
  leaves eigenvectors unchanged; with ``drop_isotropic=True`` (default) it is
  dropped, because in high dimension (p ~ 100) the remaining part can be many
  orders of magnitude below c0 and would be lost to float64 rounding.
  Caveat (not from the paper, observed here): for p ~ 100 and n ~ 1000 the
  off-diagonal KDE weights are ~exp(-27) or smaller, so the M terms are
  negligible and, under 'slice_cov', C_Z is essentially
  sum_l pi_l 2 Sigma_l^-1 / h_l^2 - 2/h^2 I (a slice-precision kernel).
"""

import time

import numpy as np

from .baselines import whitening_matrix

METHOD_VERSION = 'yao_cim_v1'

DEFAULTS = {
    'n_slices': 5,            # paper Table 1 uses L = 5 (recommends 3-5)
    'bandwidth_scale': 1.0,   # multiplier on the Bowman-Foster rule (1 = paper)
    'slice_bandwidth': 'slice_cov',  # Sigma in the slice rule: 'slice_cov' | 'pooled'
    'standardize': True,      # Z = Sigma^-1/2 (X - mean), Props. 3.2-3.3
    'drop_isotropic': True,   # drop c0 I (eigenvectors unchanged), see module doc
    'h_output': 'directions',  # 'directions' or 'cim_x' (see fit_yao_cim)
    'chunk_size': 512,
}


# ----------------------------------------------------------------------------
# Bandwidth and slicing
# ----------------------------------------------------------------------------

def bowman_foster_bandwidth(n, p, scale=1.0):
    """Scalar h of H = (4/(p+2))^{1/(p+4)} Sigma^{1/2} n^{-1/(p+4)} (paper Sec. 3.5).

    In standardized coordinates (Sigma_Z = I) the kernel covariance is h^2 I.
    """
    return float(scale * (4.0 / (p + 2)) ** (1.0 / (p + 4)) * n ** (-1.0 / (p + 4)))


def slice_labels(y, n_slices):
    """Slice index per observation (paper Sec. 3.4-3.5).

    A response with at most ``n_slices`` distinct values is treated as discrete
    (one slice per level, eq. (7)); otherwise the observations are cut by the
    rank of y into ``n_slices`` equal-frequency slices (sizes differ by <= 1).
    """
    y = np.asarray(y).ravel()
    levels, inv = np.unique(y, return_inverse=True)
    if len(levels) <= n_slices:
        return inv
    lab = np.empty(len(y), dtype=int)
    for l, idx in enumerate(np.array_split(np.argsort(y, kind='stable'), n_slices)):
        lab[idx] = l
    return lab


# ----------------------------------------------------------------------------
# J_2 closed form
# ----------------------------------------------------------------------------

def _kde_second_moment_iso(X, h, chunk_size=512):
    """M = sum_ij w_ij d_ij d_ij' / sum_ij w_ij for an isotropic kernel S = h^2 I.

    w_ij = exp(-||x_i - x_j||^2 / (4 h^2)); returns (M, log_shift) where
    log_shift is the largest off-diagonal log-weight (for diagnostics).
    """
    X = np.asarray(X, dtype=np.float64)
    n, p = X.shape
    if n < 2:
        return np.zeros((p, p)), -np.inf
    X = X - X.mean(0)            # delta_ij is translation invariant
    sq = np.einsum('ij,ij->i', X, X)
    inv4h2 = 1.0 / (4.0 * h * h)

    def logw_rows(lo, hi):
        D2 = sq[lo:hi, None] + sq[None, :] - 2.0 * X[lo:hi] @ X.T
        np.maximum(D2, 0.0, out=D2)
        L = -D2 * inv4h2
        L[np.arange(hi - lo), np.arange(lo, hi)] = -np.inf   # exclude i = j
        return L

    starts = range(0, n, chunk_size)
    m = max(logw_rows(lo, min(lo + chunk_size, n)).max() for lo in starts)
    r = np.zeros(n)              # row sums of exp(logw - m)
    WX = np.zeros((n, p))        # W~ X
    for lo in starts:
        hi = min(lo + chunk_size, n)
        Wc = np.exp(logw_rows(lo, hi) - m)
        r[lo:hi] = Wc.sum(1)
        WX[lo:hi] = Wc @ X
    # sum_{i != j} w~_ij d d' = 2 (X' diag(r) X - X' W~ X)
    T = 2.0 * ((X * r[:, None]).T @ X - X.T @ WX)
    T = 0.5 * (T + T.T)
    s = r.sum()
    # M = e^m T / (n + e^m s), in log scale
    log_den = np.logaddexp(np.log(n), m + np.log(s)) if s > 0 else np.log(n)
    return T * np.exp(m - log_den), float(m)


def j2_gaussian_kde(X, bandwidth, chunk_size=512, return_parts=False):
    """f^2-method DIM J_2(f) = 4 int grad f grad f' / int f^2 of a Gaussian KDE.

    f(x) = n^-1 sum_i phi_p(x - x_i; 0, S). ``bandwidth`` is either a scalar h
    (S = h^2 I) or a (p, p) kernel covariance S (= H^2 in the paper).
    Closed form (module docstring, (d)):  J_2 = 2 S^-1 - S^-1 M S^-1.
    A general S is handled by affine equivariance: with U = S^-1/2 X the KDE has
    kernel N(0, I) and J_2(f_X) = S^-1/2 J_2(f_U) S^-1/2.

    With ``return_parts`` returns (J2, iso, aniso) with J2 = iso + aniso,
    iso = 2 S^-1 and aniso = -S^-1 M S^-1.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    p = X.shape[1]
    bw = np.asarray(bandwidth, dtype=np.float64)
    if bw.ndim == 0:
        h = float(bw)
        M, _ = _kde_second_moment_iso(X, h, chunk_size)
        iso = (2.0 / h ** 2) * np.eye(p)
        aniso = -M / h ** 4
    else:
        ev, U = np.linalg.eigh(0.5 * (bw + bw.T))
        S_isqrt = (U / np.sqrt(ev)) @ U.T
        M, _ = _kde_second_moment_iso(X @ S_isqrt, 1.0, chunk_size)
        iso = 2.0 * S_isqrt @ S_isqrt
        aniso = -S_isqrt @ M @ S_isqrt
    J2 = iso + aniso
    if return_parts:
        return J2, iso, aniso
    return J2


# ----------------------------------------------------------------------------
# CIM
# ----------------------------------------------------------------------------

def _sample_cov(X):
    Xc = X - X.mean(0)
    return Xc.T @ Xc / len(X)


def _kde_j2_parts(X, n_s, p, scale, cov, chunk_size):
    """(iso_scalar, matrix_part, h, max_logw) of J_2 for the KDE with kernel h(n_s)^2 cov.

    J_2 = iso_scalar * I + matrix_part; a kernel covariance proportional to I
    (cov ~ I) puts 2/h^2 into iso_scalar so that it can be dropped exactly.
    """
    h = bowman_foster_bandwidth(n_s, p, scale)
    if np.allclose(cov, np.eye(p), rtol=0.0, atol=1e-8):
        M, m = _kde_second_moment_iso(X, h, chunk_size)
        return 2.0 / h ** 2, -M / h ** 4, h, m
    ev = np.linalg.eigvalsh(cov)
    if ev.min() <= 1e-10 * max(ev.max(), 1e-300):
        raise ValueError(
            f'yao_cim: singular covariance for a KDE sample of size {n_s} in p={p}; '
            "use fewer slices or slice_bandwidth='pooled'")
    _, iso, aniso = j2_gaussian_kde(X, h ** 2 * cov, chunk_size, return_parts=True)
    return 0.0, iso + aniso, h, float('nan')


def cim_matrix(Z, y, n_slices=5, bandwidth_scale=1.0, slice_bandwidth='slice_cov',
               drop_isotropic=True, chunk_size=512):
    """CIM estimate C = sum_l pi_l J_2(p_l) - J_2(p) (Prop. 3.4, eq. (7), f^2 method).

    Every KDE uses the Bowman-Foster kernel covariance h(n_s)^2 Sigma_s
    (Sec. 3.5), n_s the size of the sample it is fitted to. Sigma_s is the
    sample covariance of all of ``Z`` for the marginal density, and for slice l
    either the slice's own sample covariance (``slice_bandwidth='slice_cov'``,
    default: the rule applied literally to the X-observations of the slice) or
    the pooled covariance of ``Z`` (``'pooled'``). With standardized ``Z``
    (Sigma_Z = I) the marginal kernel, and with 'pooled' every kernel, is
    isotropic; the sum of the isotropic terms c0 I (``info['isotropic_offset']``)
    is dropped when ``drop_isotropic`` (eigenvectors unchanged).
    Returns (C, info).
    """
    Z = np.asarray(Z, dtype=np.float64)
    n, p = Z.shape
    if slice_bandwidth not in ('slice_cov', 'pooled'):
        raise ValueError(f'unknown slice_bandwidth {slice_bandwidth!r}')
    lab = slice_labels(y, n_slices)
    S_all = _sample_cov(Z)
    iso0, mat0, h, m0 = _kde_j2_parts(Z, n, p, bandwidth_scale, S_all, chunk_size)
    c0, C = -iso0, -mat0
    sizes, hs = [], []
    for l in np.unique(lab):
        Zl = Z[lab == l]
        n_l = len(Zl)
        pi_l = n_l / n
        cov_l = _sample_cov(Zl) if slice_bandwidth == 'slice_cov' else S_all
        iso_l, mat_l, h_l, _ = _kde_j2_parts(Zl, n_l, p, bandwidth_scale, cov_l, chunk_size)
        c0 += pi_l * iso_l
        C = C + pi_l * mat_l
        sizes.append(int(n_l)); hs.append(h_l)
    if not drop_isotropic:
        C = C + c0 * np.eye(p)
    C = 0.5 * (C + C.T)
    info = dict(n_slices_used=len(sizes), slice_sizes=sizes, bandwidth=h,
                slice_bandwidths=hs, slice_bandwidth=slice_bandwidth,
                isotropic_offset=float(c0), isotropic_dropped=bool(drop_isotropic),
                max_offdiag_logw=float(m0))
    return C, info


def cim_directions(X, y, n_slices=5, bandwidth_scale=1.0, slice_bandwidth='slice_cov',
                   standardize=True, drop_isotropic=True, chunk_size=512):
    """Paper's practical CIM: standardize, C_Z, eigen-decompose, map back.

    Returns dict(G=(p,p) directions in X coordinates (columns, decreasing
    eigenvalue; G = Sigma^-1/2 Gamma_Z, Prop. 3.3, columns normalized to unit
    length), eigvals, C_Z, C_X = Sigma^-1/2 C_Z Sigma^-1/2 (Prop. 3.2),
    Sigma_isqrt, info).
    """
    X = np.asarray(X, dtype=np.float64)
    n, p = X.shape
    if standardize:
        # Sigma^-1/2 from the sample covariance (ddof = 0), no shrinkage.
        S_isqrt = whitening_matrix(X, shrinkage=0.0)[0]
    else:
        S_isqrt = np.eye(p)
    Z = (X - X.mean(0)) @ S_isqrt
    C_Z, info = cim_matrix(Z, y, n_slices, bandwidth_scale, slice_bandwidth,
                           drop_isotropic, chunk_size)
    ev, Gam = np.linalg.eigh(C_Z)
    order = np.argsort(ev)[::-1]
    ev, Gam = ev[order], Gam[:, order]
    G = S_isqrt @ Gam
    G = G / np.linalg.norm(G, axis=0, keepdims=True)
    C_X = S_isqrt @ C_Z @ S_isqrt
    return dict(G=G, eigvals=ev, C_Z=C_Z, C_X=0.5 * (C_X + C_X.T),
                Sigma_isqrt=S_isqrt, info=info)


def nested_direction_matrix(G, eigvals):
    """Symmetric matrix whose top-k eigenvectors span span(G[:, :k]) for every k.

    G (columns ordered by decreasing ``eigvals``) is orthonormalized by QR,
    which preserves the nested spans; returns Q diag(eigvals) Q'.
    """
    Q, R = np.linalg.qr(G)
    Q = Q * np.sign(np.diag(R))[None, :]
    H = (Q * eigvals[None, :]) @ Q.T
    return 0.5 * (H + H.T)


def fit_yao_cim(V0, Y0, ctx=None, cfg=None, seed=0):
    """AMS estimator interface for ``yao_cim`` (reference-free, deterministic).

    Runs ``cim_directions`` on the control sample (V0, Y0) with the settings in
    ``cfg`` (keys of ``DEFAULTS``) and returns dict(H, d=None, info).

    H is a (p, p) symmetric matrix in the original V coordinates:
      * h_output='directions' (default): H = Q diag(lambda) Q' where Q
        orthonormalizes (QR, nested spans) the paper's directions
        G = Sigma^-1/2 Gamma_Z, lambda = eigenvalues of C_Z. Its top-k
        eigenvectors span exactly the paper's k-dimensional CS estimate
        (right eigenvectors of C_X Sigma_X, Prop. 3.3) for every k.
      * h_output='cim_x': H = Sigma^-1/2 C_Z Sigma^-1/2, the CIM estimate in V
        coordinates (Prop. 3.2); its eigenvectors differ from G unless
        Sigma ~ I.
    In the AMS DGP Cov(V) = Q Cov(Z) Q' = I (each mixture coordinate has
    variance 0.36 + 0.8^2 = 1), so Sigma_hat ~ I, the back-transform is close
    to the identity and both outputs are close to C_Z ~ (J_{V|Y} - J_V) up to
    the dropped isotropic constant. Eigenvalues are those of the f^2-surrogate
    CIM (not guaranteed PSD); with drop_isotropic=True they are shifted by
    -info['isotropic_offset'].
    """
    t0 = time.time()
    c = dict(DEFAULTS)
    c.update(cfg or {})
    out = cim_directions(V0, Y0, n_slices=int(c['n_slices']),
                         bandwidth_scale=float(c['bandwidth_scale']),
                         slice_bandwidth=str(c['slice_bandwidth']),
                         standardize=bool(c['standardize']),
                         drop_isotropic=bool(c['drop_isotropic']),
                         chunk_size=int(c['chunk_size']))
    if c['h_output'] == 'directions':
        H = nested_direction_matrix(out['G'], out['eigvals'])
    elif c['h_output'] == 'cim_x':
        H = out['C_X']
    else:
        raise ValueError(f"unknown h_output {c['h_output']!r}")
    info = dict(out['info'])
    info.update(method='yao_cim', version=METHOD_VERSION, seed=int(seed),
                settings={k: c[k] for k in DEFAULTS},
                eigvals_top=[float(v) for v in out['eigvals'][:10]],
                runtime_sec=time.time() - t0)
    return dict(H=H, d=None, info=info)
