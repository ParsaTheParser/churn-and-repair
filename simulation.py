import json
import sys
import time
from pathlib import Path
import igraph as ig
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wishart
from hubrepair import BLUE, GRAY, GREEN, ORANGE, RED, get_layout, kkt, lam_S, make_network, patterns, two_stage_theorem

# Simulation of Section 5.1: hub failures with backup links (Table 1, Figures 1 
# and 2). p = 150, three hubs that go down independently with probability 1/2.
# It fits the repair-aware and the repair-blind estimator at n0, 4(n0), 16(n0),  
# 64(n0) with the tuning of the main theorem (nothing is chosen from the data).

out = Path(__file__).parent / "results"
out.mkdir(exist_ok=True)

p = 150
net = make_network(p, n_hubs=3, hub_frac=0.3, er_deg=1.0, n_backup=6, seed=7)
Theta0, phi0, R = net["Theta"], net["phi"], net["repairs"]
hubs, E = net["hubs"], net["edges"]
true_edges = set(E)
backups = {tuple(sorted(e)) for h in hubs for e in net["P"][h]}
# The smallest true edge tau_3, and the smallest cap the theorem allows:
tau3 = min(abs(Theta0[e]) for e in true_edges)
dcap = tau3 / 2
# n0 is chosen so that pi_min^{-2} sqrt((p + q + m) log p / n0) = 0.25.
n0 = 478456

def run(who, mult):
    n = n0 * mult
    rng = np.random.default_rng(1000 + mult)
    # Each of the 8 patterns has probability 1/8 (each hub is up with probability 1/2).
    counts = rng.multinomial(n, [1 / 8] * 8)
    # The loss only uses the sample covariance of each pattern, so we draw it
    # directly from its Wishart distribution instead of drawing n Gaussian vectors.
    stats = []
    for (dh, S), k in zip(patterns(net), counts):
        C = np.linalg.inv(lam_S(Theta0, phi0, R, S, dh))
        Scov = wishart.rvs(df=int(k), scale=C, random_state=rng) / k
        stats.append(dict(dh=dh, S=S, n=int(k), Scov=Scov, w=k / n))
    repairs = R if who == "aware" else []
    t = time.time()
    T, ph, W, lam, mu = two_stage_theorem(repairs, stats, p, n, dcap, c=1.0)
    np.save(out / ("sim_%s_x%d.npy" % (who, mult)), T)
    Ehat = {(a, b) for a in range(p) for b in range(a + 1, p) if T[a, b] != 0}
    extra = Ehat - true_edges
    if who == "aware":
        phi_err = float(np.linalg.norm(ph - phi0))
    else:
        phi_err = float(np.linalg.norm(phi0)) # Blind uses Phi = 0.
    theta_err = float(np.linalg.norm(T - Theta0))
    row = dict(est=who, mult=mult, n=n,
        found=len(Ehat & true_edges), extra=len(extra), extra_backup=len(extra & backups),
        err_theta=theta_err, err_phi=phi_err,
        err_joint=float(np.sqrt(theta_err ** 2 + phi_err ** 2)),
        kkt=float(kkt(T, ph, repairs, stats, lam, mu, W)), secs=round(time.time() - t))
    json.dump(row, open(out / ("sim_%s_x%d.json" % (who, mult)), "w"), indent=1)
    print("%s %2dn0: found %d of %d, extra %d (backup pairs %d), joint error %.2f, %d s"
          % (who, mult, row["found"], len(E), row["extra"], row["extra_backup"], row["err_joint"], row["secs"]), flush=True)

if len(sys.argv) > 1:
    for mult in [int(m) for m in sys.argv[2].split(",")]:
        run(sys.argv[1], mult)
    sys.exit()

for mult in [1, 4, 16, 64]:
    for who in ["blind", "aware"]:
        if not (out / ("sim_%s_x%d.json" % (who, mult))).exists():
            run(who, mult)

# Table 1:
print("\n n      blind found / extra / error    aware found / extra / error")
for mult in [1, 4, 16, 64]:
    b = json.load(open(out / ("sim_blind_x%d.json" % mult)))
    a = json.load(open(out / ("sim_aware_x%d.json" % mult)))
    print("%2d n0   %3d / %2d / %.2f              %3d / %2d / %.2f"
          % (mult, b["found"], b["extra"], b["err_joint"], a["found"], a["extra"], a["err_joint"]))

lay = get_layout(p, E)
colors = [RED if i in hubs else BLUE for i in range(p)]
sizes = [10 if i in hubs else 4.5 for i in range(p)]
# Figure 1: all nodes available, and one hub down
h = hubs[0] # The hub that goes down.
B = net["P"][h] # Its backup pairs.
E_down = [e for e in E if h not in e]
fig, axs = plt.subplots(1, 2, figsize=(12, 6.2))
ig.plot(ig.Graph(n=p, edges=E), target=axs[0], layout=lay,
        vertex_color=colors, vertex_size=sizes, vertex_frame_color="black", vertex_frame_width=0.5,
        edge_color=GRAY, edge_width=0.2)
# h is down, its edges are gone and the backup edges are now on (green).
ig.plot(ig.Graph(n=p, edges=E_down + B), target=axs[1], layout=lay,
        vertex_color=["white" if i == h else colors[i] for i in range(p)],
        vertex_size=sizes,
        vertex_frame_color=["#bbbbbb" if i == h else "black" for i in range(p)],
        vertex_frame_width=0.5,
        edge_color=[GRAY] * len(E_down) + [GREEN] * len(B),
        edge_width=[0.2] * len(E_down) + [1.8] * len(B))
axs[0].set_title("(a) All nodes available\n%d edges" % len(E), fontsize=16)
axs[1].set_title("(b) One hub down\n%d edges lost, %d backup edges on (green)" % (len(E) - len(E_down), len(B)), fontsize=16)
for ax in axs:
    ax.set_axis_off()
fig.subplots_adjust(left=0.0, right=1.0, top=0.86, bottom=0.0, wspace=-0.05)
fig.savefig(out / "410_fig1.pdf")
# Figure 2: the true network and three estimates
panels = [("(a) True network\n%d edges" % len(E), E, None)]
for name, f in [("(b) Repair-blind, 4n", "sim_blind_x4.npy"),
                ("(c) Repair-aware, n", "sim_aware_x1.npy"),
                ("(d) Repair-aware, 4n", "sim_aware_x4.npy")]:
    T = np.load(out / f)
    Ehat = [(a, b) for a in range(p) for b in range(a + 1, p) if T[a, b] != 0]
    found = len([e for e in Ehat if e in true_edges])
    panels.append(("%s\n%d out of %d edges found, %d extra" % (name, found, len(E), len(Ehat) - found), Ehat, T))

fig, axs = plt.subplots(2, 2, figsize=(12, 12.4))
for ax, (title, Ehat, T) in zip(axs.ravel(), panels):
    # True edges are thin and gray, extra edges are orange and wider.
    Ehat = sorted(Ehat, key=lambda e: e not in true_edges)
    ig.plot(ig.Graph(n=p, edges=Ehat), target=ax, layout=lay,
            vertex_color=colors, vertex_size=sizes,
            vertex_frame_color="black", vertex_frame_width=0.5,
            edge_color=[GRAY if e in true_edges else ORANGE for e in Ehat],
            edge_width=[0.2 if e in true_edges else 0.25 + 4 * abs(T[e]) for e in Ehat])
    ax.set_title(title, fontsize=16)
    ax.set_axis_off()
fig.subplots_adjust(left=0.0, right=1.0, top=0.95, bottom=0.0, wspace=-0.05, hspace=0.1)
fig.savefig(out / "410_fig2.pdf")