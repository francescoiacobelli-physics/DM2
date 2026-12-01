#!/usr/bin/env python3
"""
Pair distribution functions g(r) per a-SiO2: Si-Si, O-O, Si-O.

Input: file xyz come quelli prodotti da lammps2xyz.py (righe "Specie x y z",
con la riga "box Lx Ly Lz"); in alternativa la cella si passa con --box.
Cella ortorombica con PBC (minima immagine, quindi rmax <= L/2).

Normalizzazione (con V = volume della cella, volume di guscio esatto):
    g_ab(r) = V / (N_a * N_b') * n_ab(r) / V_guscio(r)
con N_b' = N_b per a != b e N_b' = N_a - 1 per a = b, e n_ab(r) il numero di
coppie ordinate (i in a, j in b) con distanza nel bin. Per un gas ideale g = 1.

Si possono passare piu' file: le g(r) vengono mediate sulle configurazioni.
Con --block2 si passa un secondo blocco di configurazioni: la g(r) viene
calcolata (e mediata) in modo indipendente per i due blocchi e nel grafico
il primo blocco e' a linea continua, il secondo tratteggiato (stesso colore
per la stessa coppia).

Uso:
    python gr_sio2.py config.xyz
    python gr_sio2.py config.xyz --box 36.21762010130505 --rmax 15 --nbins 300
    python gr_sio2.py conf_*.xyz -o gr.dat --plot gr.png
    python gr_sio2.py A_*.xyz --block2 B_*.xyz --labels "MD" "generate" --plot gr.png
"""
import argparse
import sys

import numpy as np
from scipy.spatial import cKDTree

PAIRS = [("Si", "Si"), ("O", "O"), ("Si", "O")]


def read_config(path):
    species, pos, box = [], [], None
    with open(path) as f:
        for line in f:
            s = line.split("#")[0].strip()
            if not s:
                continue
            t = s.split()
            if t[0].lower() == "box" and len(t) >= 4:
                box = np.array(t[1:4], dtype=float)
                continue
            if len(t) >= 4:
                try:
                    xyz = [float(v) for v in t[1:4]]
                except ValueError:
                    continue  # riga di commento dell'header xyz
                species.append("O" if t[0].lower() == "o" else t[0].capitalize())
                pos.append(xyz)
    if not species:
        sys.exit(f"{path}: nessun atomo letto.")
    return np.array(species), np.array(pos), box


def pair_counts(pos_a, pos_b, same, box, edges):
    """Istogramma delle coppie ordinate (a, b) con PBC."""
    rmax = edges[-1]
    ta = cKDTree(pos_a, boxsize=box)
    tb = ta if same else cKDTree(pos_b, boxsize=box)
    m = ta.sparse_distance_matrix(tb, rmax, output_type="ndarray")
    r = m["v"]
    if same:
        r = r[m["i"] != m["j"]]  # esclude i = j
    return np.histogram(r, bins=edges)[0].astype(float)


def gr_one(species, pos, box, edges):
    pos = pos % box
    V = np.prod(box)
    shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    out = {}
    for a, b in PAIRS:
        pa, pb = pos[species == a], pos[species == b]
        na, nb = len(pa), len(pb)
        if na == 0 or nb == 0:
            out[(a, b)] = np.full(len(shell), np.nan)
            continue
        same = a == b
        counts = pair_counts(pa, pb, same, box, edges)
        nb_eff = nb - 1 if same else nb
        out[(a, b)] = V / (na * nb_eff) * counts / shell
    return out


def average_block(files, a, edges_holder):
    """Media delle g(r) su un blocco di file; edges_holder[0] = bordi dei bin."""
    acc, n = {p: 0.0 for p in PAIRS}, 0
    for path in files:
        species, pos, box = read_config(path)
        if a.box:
            box = np.array(a.box * 3 if len(a.box) == 1 else a.box, dtype=float)
        if box is None:
            sys.exit(f"{path}: cella non fornita (usa --box o la riga 'box Lx Ly Lz').")
        rmax = a.rmax if a.rmax is not None else box.min() / 2
        if rmax > box.min() / 2 + 1e-9:
            sys.exit(f"rmax={rmax} > L/2={box.min()/2}: non valido con la minima immagine.")
        if edges_holder[0] is None:
            edges_holder[0] = np.linspace(0.0, rmax, a.nbins + 1)
        elif abs(edges_holder[0][-1] - rmax) > 1e-9:
            sys.exit(f"{path}: rmax diverso dalle altre configurazioni ({rmax}); "
                     "fissalo con --rmax.")
        res = gr_one(species, pos, box, edges_holder[0])
        for p in PAIRS:
            acc[p] = acc[p] + res[p]
        n += 1
        print(f"{path}: {len(species)} atomi "
              f"(Si: {np.sum(species == 'Si')}, O: {np.sum(species == 'O')})")
    return {p: acc[p] / n for p in PAIRS}, n


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="file xyz del blocco 1 (piu' file = media)")
    ap.add_argument("--block2", nargs="+", metavar="FILE",
                    help="file xyz del blocco 2 (g(r) calcolata indipendentemente)")
    ap.add_argument("--labels", nargs=2, default=["blocco 1", "blocco 2"],
                    metavar=("L1", "L2"), help="etichette dei due blocchi nella legenda")
    ap.add_argument("--box", nargs="+", type=float,
                    help="Lx Ly Lz (o un solo valore per cella cubica)")
    ap.add_argument("--rmax", type=float, default=None,
                    help="raggio massimo in A (default: L/2)")
    ap.add_argument("--nbins", type=int, default=200, help="numero di bin (default 200)")
    ap.add_argument("-o", "--output", default="gr_sio2.dat", help="file di output")
    ap.add_argument("--plot", help="salva un grafico (png/pdf) con matplotlib")
    a = ap.parse_args()

    edges_holder = [None]
    blocks = [average_block(a.files, a, edges_holder)]
    if a.block2:
        print("--- blocco 2 ---")
        blocks.append(average_block(a.block2, a, edges_holder))
    edges = edges_holder[0]
    r = 0.5 * (edges[1:] + edges[:-1])

    cols, header = [r], ["r[A]"]
    for b, (g, n) in enumerate(blocks):
        for p in PAIRS:
            cols.append(g[p])
            header.append(f"g_{p[0]}{p[1]}_b{b+1}")
    hdr = "  ".join(header) + "   (blocchi: " + "; ".join(
        f"b{b+1}={a.labels[b]} ({blocks[b][1]} conf.)" for b in range(len(blocks))) + ")"
    np.savetxt(a.output, np.column_stack(cols), header=hdr, fmt="%.8f")
    print(f"Scritto {a.output}")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colors = {p: f"C{k}" for k, p in enumerate(PAIRS)}
        styles = ["-", "--"]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for b, (g, n) in enumerate(blocks):
            for p in PAIRS:
                ax.plot(r, g[p], color=colors[p], ls=styles[b],
                        label=f"{p[0]}-{p[1]} ({a.labels[b]})")
        ax.axhline(1.0, color="gray", lw=0.5)
        ax.set_xlabel("r (Å)")
        ax.set_ylabel("g(r)")
        ax.legend(ncol=2 if len(blocks) > 1 else 1, fontsize=8)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=150)
        print(f"Scritto {a.plot}")


if __name__ == "__main__":
    main()