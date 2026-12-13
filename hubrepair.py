import itertools
import random
import igraph as ig
import numpy as np

# Repair-aware two-stage hubs weighted graphical lasso under hub churn and repair.
# The model (simulated hub network, availability patterns, Lambda_S), the estimator
# (loss, exact solver, hub weights, theorem tuning, BIC tuning) and the plot settings.
# The model: a network with p nodes, the hubs are 0, ..., n_hubs - 1. Each
# hub connects to hub_frac of the other nodes, the rest is a sparse random 
# graph. Each hub h gets n_backup backup pairs P_h among its neighbours.
def make_network(p, n_hubs, hub_frac, er_deg, n_backup, seed):
    rng = np.random.default_rng(seed)
    hubs = list(range(n_hubs))
    others = list(range(n_hubs, p))
    E = set()
    for h in hubs:
        k = max(3, int(hub_frac * len(others)))
        for v in rng.choice(others, k, replace=False):
            E.add((h, int(v)))
    m = int(er_deg * len(others) / 2)
    while sum(1 for a, b in E if a >= n_hubs) < m:
        a, b = sorted(rng.choice(others, 2, replace=False))
        E.add((int(a), int(b)))
    Theta = np.zeros((p, p))
    for a, b in E:
        v = rng.uniform(0.25, 0.5) * rng.choice([-1, 1])
        Theta[a, b] = v
        Theta[b, a] = v
    # Backup pairs:
    P = {}
    for h in hubs:
        nb = sorted(v for a, b in E for v in (a, b) if h in (a, b) and v != h and v >= n_hubs)
        cand = [(a, b) for a, b in itertools.combinations(nb, 2) if Theta[a, b] == 0]
        idx = rng.choice(len(cand), min(n_backup, len(cand)), replace=False)
        P[h] = [tuple(cand[i]) for i in idx]
    # Repairs Phi: one for each backup pair (a, b) of each hub h
    repairs = []
    phi = []
    for h in hubs:
        for a, b in P[h]:
            repairs.append((a, b, h))
            phi.append(rng.uniform(0.25, 0.5) * rng.choice([-1, 1]))
    phi = np.array(phi)
    # Big enough diagonal so every Lambda_S is positive definite. 
    extra = np.zeros(p)
    for (a, b, h), v in zip(repairs, phi):
        extra[a] += abs(v)
        extra[b] += abs(v)
    np.fill_diagonal(Theta, np.abs(Theta).sum(1) + extra + 0.5)
    return dict(p=p, Theta=Theta, hubs=hubs, P=P, repairs=repairs, phi=phi, edges=sorted(E))

# All availability patterns: which hubs are down, and the set S of nodes that are up.
def patterns(net):
    out = []
    for down in itertools.product([0, 1], repeat=len(net["hubs"])):
        dh = tuple(h for h, d in zip(net["hubs"], down) if d)
        S = [i for i in range(net["p"]) if i not in dh]
        out.append((dh, S))
    return out

# Lambda_S = Theta_SS plus the repairs of the down hubs 
def lam_S(Theta, phi, repairs, S, dh):
    L = Theta.copy()
    for (a, b, h), v in zip(repairs, phi):
        if h in dh:
            L[a, b] += v
            L[b, a] += v
    return L[np.ix_(S, S)]

# Each pattern is a dict with S: nodes that are up, dh: hubs that are down,
# n: number of observations, Scov: sample covariance of X_S, w: n / (total n).
# Repairs is the list of (a, b, h). Repairs = [] for the repair-blind estimator.

# Loss l_n and its gradients in theta_ab (a <= b) and in phi:
def smooth(Theta, phi, repairs, stats):
    p = len(Theta)
    f = 0.0
    G = np.zeros((p, p))
    gphi = np.zeros(len(repairs))
    for s in stats:
        A = lam_S(Theta, phi, repairs, s["S"], s["dh"])
        try:
            c = np.linalg.cholesky(A)
        except np.linalg.LinAlgError:
            return np.inf, None, None
        Ai = np.linalg.inv(A)
        f += s["w"] * (-2 * np.log(np.diag(c)).sum() + np.sum(s["Scov"] * A))
        D = s["w"] * (s["Scov"] - Ai)
        G[np.ix_(s["S"], s["S"])] += D
        pos = {g: i for i, g in enumerate(s["S"])}
        for r, (a, b, h) in enumerate(repairs):
            if h in s["dh"]:
                gphi[r] += 2 * D[pos[a], pos[b]]
    # theta_ab with a < b sits in two entries of Lambda_S, so its derivative counts twice.
    Gt = 2 * G
    np.fill_diagonal(Gt, np.diag(G))
    return f, Gt, gphi

def loss(Theta, phi, repairs, stats):
    return smooth(Theta, phi, repairs, stats)[0]

# Largest violation of the optimality (KKT) conditions, 0 at the exact minimizer.
def kkt(Theta, phi, repairs, stats, lam, mu, W):
    _, G, gp = smooth(Theta, phi, repairs, stats)
    iu = np.triu_indices(len(Theta), 1)
    g, x, pw = G[iu], Theta[iu], (lam * W)[iu]
    v1 = np.where(x != 0, np.abs(g + pw * np.sign(x)), np.maximum(np.abs(g) - pw, 0)).max()
    v2 = 0.0
    if len(phi):
        v2 = np.where(phi != 0, np.abs(gp + mu * np.sign(phi)), np.maximum(np.abs(gp) - mu, 0)).max()
    return max(v1, v2, np.abs(np.diag(G)).max())

# proximal gradient (FISTA):
def fista(Theta0, repairs, stats, lam, mu, W, iters=50000, tol=1e-4):
    P = lam * W.copy()
    np.fill_diagonal(P, 0.0)
    pm = mu * np.ones(len(repairs))

    def soft(z, t):
        return np.sign(z) * np.maximum(np.abs(z) - t, 0)

    def prox(T, ph, t):
        U = np.triu(soft(T, t * P), 1)
        return U + U.T + np.diag(np.diag(T)), soft(ph, t * pm)

    def F(T, ph):
        return smooth(T, ph, repairs, stats)[0] + np.sum(np.triu(P, 1) * np.abs(T)) + np.sum(pm * np.abs(ph))

    X, xp = Theta0.copy(), np.zeros(len(repairs))
    Y, yp = X.copy(), xp.copy()
    tk, L = 1.0, 1.0
    for it in range(iters):
        fy, Gy, gy = smooth(Y, yp, repairs, stats)
        if Gy is None:
            Y, yp = X.copy(), xp.copy()
            fy, Gy, gy = smooth(Y, yp, repairs, stats)
        # Backtracking, this also keeps every Lambda_S positive definite.
        while True:
            Z, zp = prox(Y - Gy / L, yp - gy / L, 1 / L)
            fz = smooth(Z, zp, repairs, stats)[0]
            dT, dp = np.triu(Z - Y), zp - yp
            if fz <= fy + np.sum(np.triu(Gy) * dT) + gy @ dp + 0.5 * L * (np.sum(dT ** 2) + dp @ dp):
                break
            L *= 2
        tk1 = (1 + np.sqrt(1 + 4 * tk * tk)) / 2
        Yn = Z + ((tk - 1) / tk1) * (Z - X)
        ypn = zp + ((tk - 1) / tk1) * (zp - xp)
        # We restart the momentum if it goes uphill.
        if F(Yn, ypn) > F(Z, zp):
            Yn, ypn, tk1 = Z.copy(), zp.copy(), 1.0
        X, xp, Y, yp, tk = Z, zp, Yn, ypn, tk1
        L *= 0.9
        if it % 50 == 49 and kkt(X, xp, repairs, stats, lam, mu, W) < tol:
            break
    return X, xp

# Coordinates: theta_aa, theta_ab (a < b), phi_r
def _pack(T, ph):
    return np.r_[np.diag(T), T[np.triu_indices(len(T), 1)], ph]

def _unpack(x, p, nR):
    T = np.zeros((p, p))
    T[np.diag_indices(p)] = x[:p]
    iu = np.triu_indices(p, 1)
    m = len(iu[0])
    T[iu] = x[p:p + m]
    T = T + np.triu(T, 1).T
    return T, x[p + m:p + m + nR]

# Active-set Newton:
def polish(T, ph, repairs, stats, lam, mu, W, rounds=30):
    p = len(T)
    nR = len(repairs)
    coords = [("t", a, a, None) for a in range(p)]
    coords += [("t", a, b, None) for a in range(p) for b in range(a + 1, p)]
    coords += [("f", a, b, h) for (a, b, h) in repairs]
    pw = np.r_[np.zeros(p), (lam * W)[np.triu_indices(p, 1)], mu * np.ones(nR)]
    free = pw == 0
    x = _pack(T, ph)

    def grad(x):
        Tm, phm = _unpack(x, p, nR)
        f, G, gp = smooth(Tm, phm, repairs, stats)
        if G is None:
            return np.inf, None
        return f, np.r_[np.diag(G), G[np.triu_indices(p, 1)], gp]

    def hess(x, act):
        Tm, phm = _unpack(x, p, nR)
        idx = np.where(act)[0]
        H = np.zeros((len(idx), len(idx)))
        for s in stats:
            Ai = np.linalg.inv(lam_S(Tm, phm, repairs, s["S"], s["dh"]))
            pos = {g: i for i, g in enumerate(s["S"])}
            # Each coordinate is one or two (row, col) entries of Lambda_S.
            ent = []
            for k in idx:
                kind, a, b, h = coords[k]
                if (kind == "f" and h not in s["dh"]) or a not in pos or b not in pos:
                    ent.append(None)
                    continue
                i, j = pos[a], pos[b]
                ent.append([(i, j)] if i == j else [(i, j), (j, i)])
            for u, eu in enumerate(ent):
                if eu is None:
                    continue
                for v in range(u, len(ent)):
                    ev = ent[v]
                    if ev is None:
                        continue
                    val = s["w"] * sum(Ai[c1, r2] * Ai[c2, r1] for (r1, c1) in eu for (r2, c2) in ev)
                    H[u, v] += val
                    if u != v:
                        H[v, u] += val
        return H, idx

    for _ in range(rounds):
        act = (x != 0) | free
        for _ in range(40):
            _, g = grad(x)
            sg = np.sign(x)
            H, idx = hess(x, act)
            gA = (g + pw * sg)[idx]
            d = np.zeros_like(x)
            d[idx] = -np.linalg.solve(H, gA)
            # A coordinate is not allowed to change sign in one step. It stops at zero.
            cross = act & ~free & (x != 0) & (np.sign(x + d) != sg) & (d != 0)
            t = 1.0
            if cross.any():
                t = min(1.0, np.min(np.abs(x[cross] / d[cross])))
            while grad(x + t * d)[1] is None:
                t *= 0.5
            x = x + t * d
            if cross.any() and t < 1.0:
                hit = cross & (np.abs(x) < 1e-12 + 1e-9 * np.abs(d))
                x[hit] = 0.0
                act &= ~hit
            if np.abs(gA).max() < 1e-11:
                break
        _, g = grad(x)
        viol = (x == 0) & ~free & (np.abs(g) > pw * (1 + 1e-9))
        if not viol.any():
            break
        j = np.argmax(np.where(viol, np.abs(g) - pw, -np.inf))
        x[j] = -np.sign(g[j]) * 1e-8
    return _unpack(x, p, nR)

# Exact minimizer: 
def fit(Theta0, repairs, stats, lam, mu, W):
    T, ph = fista(Theta0, repairs, stats, lam, mu, W)
    return polish(T, ph, repairs, stats, lam, mu, W)

def hub_weights(T, eps=0.05, dcap=None, g1=1.0, g2=1.0):
    off = np.abs(T - np.diag(np.diag(T)))
    d = off.sum(1)
    if dcap is None:
        dc = np.maximum(d, eps)
    else:
        dc = np.minimum(dcap, np.maximum(d, eps))
    return 1.0 / (np.maximum(off, eps) ** g1 * np.outer(dc, dc) ** g2)

# Two-stage estimator with the tuning of the main theorem.
# Stage 1: unit weights, lam = mu = c delta_n
# Stage 2: capped hub weights, lam = c delta_n / w_lower, mu = c delta_n
def two_stage_theorem(repairs, stats, p, n, dcap, c=1.0, eps=0.05):
    delta = np.sqrt(np.log(p) / n)
    w_lower = 1.0 / (max(1.0, eps) * dcap ** 2)
    T1, ph1 = fit(np.eye(p), repairs, stats, c * delta, c * delta, np.ones((p, p)))
    W = hub_weights(T1, eps=eps, dcap=dcap)
    T2, ph2 = fit(T1, repairs, stats, c * delta / w_lower, c * delta, W)
    return T2, ph2, W, c * delta / w_lower, c * delta

# We fit over lam = mu = c sqrt(log p / n) for each c in cs and pick c by
# BIC(c) = n l_n + log(n) * (nonzero theta_ab above the diagonal + nonzero phi).
def bic_path(repairs, stats, p, W, cs, Theta0=None):
    n = sum(s["n"] for s in stats)
    d = np.sqrt(np.log(p) / n)
    T = np.eye(p) if Theta0 is None else Theta0
    best = None
    for c in sorted(cs, reverse=True): # Strong to weak penalty
        T, ph = fit(T, repairs, stats, c * d, c * d, W)
        df = int(np.sum(np.triu(T, 1) != 0) + np.sum(ph != 0))
        bic = n * loss(T, ph, repairs, stats) + np.log(n) * df
        if best is None or bic < best[0]:
            best = (bic, c, T, ph)
    return best

# Two-stage estimator with both constants chosen by BIC, weights rescaled to median one.
def two_stage_bic(repairs, stats, p, cs):
    _, c1, T1, ph1 = bic_path(repairs, stats, p, np.ones((p, p)), cs)
    W = hub_weights(T1)
    W = W / np.median(W[np.triu_indices(p, 1)])
    _, c2, T2, ph2 = bic_path(repairs, stats, p, W, cs, Theta0=T1)
    return T2, ph2, c2

BLUE = "#1f3f9a"
RED = "#e41a1c"
GRAY = "#6e6e6e"
ORANGE = "#f28e2b"
GREEN = "#1a9850"

def get_layout(p, E):
    random.seed(1)
    ig.set_random_number_generator(random)
    start = np.random.default_rng(1).random((p, 2)).tolist()
    return ig.Graph(n=p, edges=E).layout_fruchterman_reingold(seed=start, niter=5000)