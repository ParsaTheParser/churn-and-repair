import glob
import json
import os
import random
import sys
from pathlib import Path
import igraph as ig
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms
import networkx as nx
import numpy as np
import pandas as pd
from hubrepair import BLUE, GRAY, ORANGE, RED, fit, hub_weights, loss, two_stage_bic

# Application of Section 5.2: the November 13, 2024 substation outage in SoCal 
# circuit 3 (Table 2 and Figure 3). Hub: side-A main bus 1041. Backups: (a, 1052) 
# for the five other side-A buses. Both stages are tuned by BIC, as in McGillivray 
# et al. (2020), and compared with the repair-blind estimator by the held-out loss.

here = Path(__file__).parent
REPO = here / "data" / "digital-twin-dataset"
VOLT = here / "data" / "socal_voltages_nov2024"

# Voltage magnitudes for November 12-14, 2024 at 10 s resolution 
if len(sys.argv) > 1 and sys.argv[1] == "download":
    sys.path.insert(0, str(REPO))
    from dataset_api_client import DatasetApiClient
    # Three phases for the 277 V meters, line-to-line voltages for the two 2.4 kV main buses
    meters = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 19, 20, 21, 22, 23, 24]
    registers = ["egauge_%d-L%d" % (m, k) for m in meters for k in (1, 2, 3)]
    registers += ["egauge_%d-V_%s" % (m, ph) for m in (17, 18) for ph in ("ab", "bc", "ca")]
    DatasetApiClient().download_data(magnitudes_for=registers,
                                     time_range=("2024-11-12T00:00:00", "2024-11-15T00:00:00"),
                                     resolution="PT10S", output_dir=VOLT)
    sys.exit()

# Closed switches and lines without a length merge their two buses, open switches are 
# removed, lines with a length and transformers are edges weighted by their admittance.
TOP = REPO / "sample_dataset" / "topology"
NET = json.load(open(TOP / "network_files" / "circuit3" / "2023-08-01T00h00m00.000000s.json"))
CABLE = pd.read_csv(REPO / "utils" / "cable_info.csv", encoding="utf-8-sig", dtype=str)
SBASE = 1e6   
VNOM_BUS = {b["name"]: b.get("nominal_voltage") for b in NET["Bus"]}
SLACK_BUSES = [g["bus"] for g in NET["GridPower"]]
OPENCLOSE = ["CB", "Switch", "Fuse", "VFI", "SwitchMultiPosition"]

# Status of a switch at time t
def status_at(st, t):
    if not isinstance(st, str) or not st.startswith("file:"):
        return st
    df = pd.read_csv(TOP / "parameter_timeseries" / st[5:])
    df["t"] = pd.to_datetime(df["t"])
    return df[df["t"] <= pd.Timestamp(t)]["str"].iloc[-1]

# AC resistance of a cable in ohm per foot
def cable_r_ohm_per_ft(rating):
    ph = rating["phase"]
    size, unit = ph["size"].split()
    mat = "Al" if ph.get("material", "Al") == "Al" else "Cu"
    col = "%s Resistance AC 60Hz 20C (Ohm/1000 ft)" % mat
    key = "MCM" if unit.upper() == "MCM" else "AWG"
    row = CABLE[CABLE[key].str.strip() == size.strip()]
    v = pd.to_numeric(row[col], errors="coerce").dropna()
    if not len(v):
        v = pd.to_numeric(row[col.replace("AC 60Hz", "DC")], errors="coerce").dropna()
    r = float(v.iloc[0]) / 1000 if len(v) else 1e-4
    return r / max(1, ph.get("cables", 1))

# Weighted Laplacian L of the circuit at time t, both grid feeds held fixed (merged into GROUND).
def build(t):
    buses = [b["name"] for b in NET["Bus"]]
    uf = nx.utils.UnionFind(buses)
    imp_edges = []
    for cat in OPENCLOSE:
        for e in NET[cat]:
            for tb in e["tbus"]:
                if status_at(tb.get("status", "NC"), t) == "NC":
                    uf.union(e["fbus"], tb["name"])
    for l in NET["Line"]:
        a, b = l["fbus"], l["tbus"][0]["name"]
        if not l.get("length") or l.get("line_rating") in (None, "None"):
            uf.union(a, b)
            continue
        r = cable_r_ohm_per_ft(l["line_rating"]) * l["length"]
        x = 0.03e-3 * l["length"] # Cable reactance 0.03 ohm per 1000 ft
        vll = (VNOM_BUS.get(a) or 277) * np.sqrt(3)
        zb = vll ** 2 / SBASE
        imp_edges.append((a, b, zb / np.hypot(r, x)))
    for tr in NET["Transformer"]:
        z = tr["percent_z"][0] / 100 * SBASE / (tr["kva"][0] * 1e3)
        imp_edges.append((tr["fbus"], tr["tbus"][0]["name"], 1 / z))
    root = {b: uf[b] for b in buses}
    G = nx.MultiGraph()
    for a, b, y in imp_edges:
        if root[a] != root[b]:
            G.add_edge(root[a], root[b], y=y)
    # Both feeds are fixed voltage sources, so they become one reference node.
    for sb in SLACK_BUSES:
        if root[sb] not in G:
            continue
        for nb in list(G.neighbors(root[sb])):
            for dat in G.get_edge_data(root[sb], nb).values():
                G.add_edge("GROUND", nb, **dat)
        G.remove_node(root[sb])
    G.add_node("GROUND")
    energized = nx.node_connected_component(G, "GROUND")
    nodes = sorted(n for n in energized if n != "GROUND")
    idx = {n: i for i, n in enumerate(nodes)}
    L = np.zeros((len(nodes), len(nodes)))
    for a, b, dat in G.subgraph(energized).edges(data=True):
        y = dat["y"]
        for u in (a, b):
            if u in idx:
                L[idx[u], idx[u]] += y
        if a in idx and b in idx:
            L[idx[a], idx[b]] -= y
            L[idx[b], idx[a]] -= y
    return dict(L=L, idx=idx, G=G.subgraph(energized).copy(), root=root)

# The 14 metered buses and their meters:
METER_BUS = {"bus_1041": "egauge_17", "bus_1052": "egauge_18", "bus_1070": "egauge_11", "bus_1083": "egauge_9",
             "bus_1089": "egauge_10", "bus_1098": "egauge_13", "bus_1076": "egauge_12", "bus_1101": "egauge_14",
             "bus_1107": "egauge_3", "bus_1113": "egauge_4", "bus_1119": "egauge_7", "bus_1125": "egauge_8",
             "bus_1161": "egauge_16", "bus_1176": "egauge_22"}
MB = sorted(METER_BUS, key=lambda b: (b not in ("bus_1041", "bus_1052"), b)) # The two main buses first
p = len(MB)

# The circuit before the outage:
pre = build("2024-11-13T17:00:00")
node_of = {b: pre["root"][b] for b in METER_BUS}
hubA = node_of["bus_1041"]
MB_S = [b for b in MB if node_of[b] != hubA] # Buses that stay up during the outage.

# Side A is everything connected to the main bus on side A.
GA = nx.Graph(pre["G"])
sideA = nx.node_connected_component(GA.subgraph([n for n in GA if n != "GROUND"]), hubA)
SIDE = {b: ("A" if node_of[b] in sideA else "B") for b in MB}

# Linear power flow: with independent injections of variance one, Theta = LL, and the 
# reference network is the support of the marginal precision on the metered buses.
Sigma = np.linalg.inv(pre["L"] @ pre["L"])
ip = [pre["idx"][node_of[b]] for b in MB]
TH_REF = np.linalg.inv(Sigma[np.ix_(ip, ip)])
REF_EDGES = {(i, j) for i in range(p) for j in range(i + 1, p) if abs(TH_REF[i, j]) > 1e-6 * np.abs(TH_REF).max()}

# Voltage fluctuations:
V = {}
for f in sorted(glob.glob(str(VOLT / "magnitudes" / "*.csv"))):
    if os.path.getsize(f) > 0:
        V[os.path.basename(f)[:-4]] = pd.read_csv(f, parse_dates=["t"]).set_index("t")["v"]
V = pd.DataFrame(V).sort_index()
VNOM = {"egauge_17": 2400.0, "egauge_18": 2400.0, "egauge_19": 9526.3, "egauge_20": 9526.3}

# We Average over the phases and convert to per unit.
def bus_series(meter):
    if meter in ("egauge_17", "egauge_18"): # The two 2.4 kV main buses (line to line).
        s = (V[meter + "-V_ab"].abs() + V[meter + "-V_bc"].abs()) / 2
    else:
        s = V[[meter + "-L%d" % k for k in (1, 2, 3)]].mean(axis=1)
    return s / VNOM.get(meter, 277.0)

X = pd.DataFrame({b: bus_series(METER_BUS[b]) for b in MB})
FEED = pd.DataFrame({"feedA": bus_series("egauge_19"), "feedB": bus_series("egauge_20")})
# Outage seen in the data (dataset time stamps), we drop 5 minutes around each switching event.
T0, T1 = pd.Timestamp("2024-11-13 17:51:00"), pd.Timestamp("2024-11-13 23:09:00")
PAD = pd.Timedelta(minutes=5)
normal = (X.index < T0 - PAD) | (X.index > T1 + PAD)
down = (X.index > T0 + PAD) & (X.index < T1 - PAD)

# X_i(t) = v_i(t) - v_i(t - step), with the changes at the two feeds 
# regressed out and values beyond six median absolute deviations clipped.

def fluct(mask, cols, step):
    Xs, Fs, ms = X[cols].iloc[::step], FEED.iloc[::step], mask[::step]
    dX, dF = Xs.diff(), Fs.diff()
    ok = ms & np.r_[False, ms[:-1]] # Both ends of the difference inside the regime.
    dX, dF = dX[ok].dropna(), dF[ok].dropna()
    idx = dX.index.intersection(dF.index)
    dX, dF = dX.loc[idx], dF.loc[idx]
    A = np.c_[np.ones(len(dF)), dF.values]
    R = dX.values - A @ np.linalg.lstsq(A, dX.values, rcond=None)[0]
    med = np.median(R, 0)
    mad = 1.4826 * np.median(np.abs(R - med), 0)
    return np.clip(R, med - 6 * mad, med + 6 * mad)

# Estimation (Table 2):

hub = MB.index("bus_1041")
backup = MB.index("bus_1052")
S = [MB.index(b) for b in MB_S]
REP = [(min(MB.index(b), backup), max(MB.index(b), backup), hub) for b in MB if SIDE[b] == "A" and b != "bus_1041"]
CS = (1, 1.5, 2, 3, 4, 6, 8, 12, 16, 32, 64) # c >= 1
STEPS = [(1, "10 s"), (3, "30 s"), (6, "1 min"), (12, "2 min"), (30, "5 min"), (60, "10 min"), (90, "15 min")]

# The two patterns: everything up, and bus 1041 down.
def stats_of(X0, X1):
    n = len(X0) + len(X1)
    return [dict(S=list(range(p)), dh=(), n=len(X0), Scov=X0.T @ X0 / len(X0), w=len(X0) / n),
            dict(S=S, dh=(hub,), n=len(X1), Scov=X1.T @ X1 / len(X1), w=len(X1) / n)]

# We refit the model on the first 70% of each regime using the BIC constant c, then score it on the remaining 30%.
def heldout(X0, X1, repairs, c):
    k0, k1 = int(0.7 * len(X0)), int(0.7 * len(X1))
    train, test = stats_of(X0[:k0], X1[:k1]), stats_of(X0[k0:], X1[k1:])
    d = np.sqrt(np.log(p) / (k0 + k1))
    T1, _ = fit(np.eye(p), repairs, train, d, d, np.ones((p, p)))
    W = hub_weights(T1)
    W = W / np.median(W[np.triu_indices(p, 1)])
    T, ph = fit(T1, repairs, train, c * d, c * d, W)
    return loss(T, ph, repairs, test)

out = here / "results"
out.mkdir(exist_ok=True)
rows = []
for step, tag in STEPS:
    Rn, Rd = fluct(normal, MB, step), fluct(down, MB_S, step)
    sd = Rn.std(0) # Standardized by the normal-regime standard deviation.
    X0, X1 = Rn / sd, Rd / sd[S]
    stats = stats_of(X0, X1)
    Ta, pa, ca = two_stage_bic(REP, stats, p, CS)
    Tb, _, cb = two_stage_bic([], stats, p, CS)
    Ehat = {(i, j) for i in range(p) for j in range(i + 1, p) if Ta[i, j] != 0}
    found = len(Ehat & REF_EDGES)
    extra = Ehat - REF_EDGES
    row = dict(step=tag, n_normal=len(X0), n_outage=len(X1), found=found, extra=len(extra),
               within_side_extra=sum(SIDE[MB[i]] == SIDE[MB[j]] for i, j in extra), c=ca,
               heldout_blind=heldout(X0, X1, [], cb), heldout_aware=heldout(X0, X1, REP, ca),
               phi=pa.tolist(), Theta=Ta.tolist())
    rows.append(row)
    print("%-6s n %d / %d | found %d of %d | extra %d (within a side %d) | c = %g | held-out loss blind %.2f, aware %.2f"
          % (tag, len(X0), len(X1), found, len(REF_EDGES), len(extra), row["within_side_extra"], ca,
             row["heldout_blind"], row["heldout_aware"]), flush=True)
json.dump(rows, open(out / "grid_results.json", "w"))

# Figure 3: reference network and the estimate at 2 minutes.

T = np.array([r for r in rows if r["step"] == "2 min"][0]["Theta"])
ref = sorted(REF_EDGES)
est = sorted((i, j) for i in range(p) for j in range(i + 1, p) if T[i, j] != 0)
found = set(est) & set(ref)
extra = set(est) - set(ref)
# Side A on the left, side B on the right.
rng = np.random.default_rng(4)
start = [[(-3 if SIDE[b] == "A" else 3) + rng.normal(0, 0.5), rng.normal(0, 1)] for b in MB]
random.seed(1)
ig.set_random_number_generator(random) # So that the layout is the same every run.
lay = ig.Graph(n=p, edges=ref).layout_fruchterman_reingold(seed=start, niter=2000)
if lay[MB.index("bus_1107")][1] < lay[MB.index("bus_1119")][1]:
    lay = ig.Layout([[x, -y] for x, y in lay.coords])
if np.mean([lay[i][0] for i, b in enumerate(MB) if SIDE[b] == "A"]) > 0:
    lay = ig.Layout([[-x, y] for x, y in lay.coords])
main = ("bus_1041", "bus_1052") # The hub and the backup main bus.
style = dict(layout=lay,
             vertex_color=[RED if b in main else BLUE for b in MB],
             vertex_size=[16 if b in main else 9 for b in MB],
             vertex_frame_color="black", vertex_frame_width=0.5,
             vertex_label=[b.replace("bus_", "") for b in MB], vertex_label_size=11, vertex_label_dist=2.4)
fig, axs = plt.subplots(1, 2, figsize=(12, 6.2))
ig.plot(ig.Graph(n=p, edges=ref), target=axs[0], edge_color=GRAY, edge_width=1.0, **style)
ig.plot(ig.Graph(n=p, edges=est), target=axs[1],
        edge_color=[GRAY if e in found else ORANGE for e in est],
        edge_width=[1.0 if e in found else 1.4 for e in est], **style)
axs[0].set_title("(a) Reference network\n%d edges" % len(ref), fontsize=16)
axs[1].set_title("(b) Estimated network, 2 minutes\n%d out of %d edges found, %d extra"
                 % (len(found), len(ref), len(extra)), fontsize=16)
for ax in axs:
    ax.set_axis_off()
    # Each side's name centred under its own network.
    below = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    for side in ("A", "B"):
        xs = [lay[i][0] for i, b in enumerate(MB) if SIDE[b] == side]
        ax.text((min(xs) + max(xs)) / 2, 0.0, "side " + side, transform=below, fontsize=13, ha="center", va="top")
fig.subplots_adjust(left=0.0, right=1.0, top=0.86, bottom=0.06, wspace=0.05)
fig.savefig(out / "410_fig3.pdf")