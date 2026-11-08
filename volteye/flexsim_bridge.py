"""Pont FlexSim → VoltEye.

FlexSim simule la ligne de production et exporte, chaque seconde, l'état de 4 machines
(1 = marche, 2 = attente, 3 = panne, 4 = réglage, 0 = autre ; voir livrables/flexsim/GUIDE_MODELE_FLEXSIM.md).
Ce module :
  1. convertit ces états en charge électrique (hypothèses STATE_LOAD) et ajoute les équipements
     auxiliaires (compresseur, éclairage, climatisation) ;
  2. calcule le signal unique que mesurerait le capteur VoltEye ;
  3. lance la désagrégation (reconnaissance CNN GAF) et l'évalue face à la vérité FlexSim ;
  4. chiffre l'énergie consommée en attente et le gain d'un arrêt automatique.

Usage : python -m volteye.flexsim_bridge [chemin.csv]   (sans argument : génère un exemple)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .recognition import Recognizer
from .signals import CLASSES, MACHINE_TYPES
from .stream import aggregate_waveform, build_site, detect_events, evaluate, measure_stream

FLEX_MACHINES = {"four": "Four", "cnc": "CNC", "soudage": "Soudage", "convoyeur": "Convoyeur"}
STATE_NAMES = {0: "autre", 1: "marche", 2: "attente", 3: "panne", 4: "réglage"}
# part de la puissance nominale consommée dans chaque état (HYPOTHÈSES)
STATE_LOAD = {
    "four": {1: 0.90, 2: 0.45, 3: 0.0, 4: 0.30, 0: 0.0},
    "cnc": {1: 0.80, 2: 0.22, 3: 0.0, 4: 0.30, 0: 0.0},
    "soudage": {1: 0.75, 2: 0.08, 3: 0.0, 4: 0.30, 0: 0.0},
    "convoyeur": {1: 0.80, 2: 0.50, 3: 0.0, 4: 0.30, 0: 0.0},
}
P_NOM = {"four": 30, "compresseur": 22, "cnc": 15, "convoyeur": 7, "eclairage": 5, "soudage": 12, "cvc": 14}
AUTO_STOP_S = 120          # arrêt automatique après 2 min d'attente
DATA = C.ROOT / "data"
START = "2026-11-05 06:00:00"


# --- Lecture de l'export FlexSim ---------------------------------------------------

def read_states(path) -> pd.DataFrame:
    """CSV FlexSim → une ligne par seconde, une colonne de code d'état par machine."""
    raw = pd.read_csv(path, sep=None, engine="python")
    cols = {c.strip().lower(): c for c in raw.columns}
    tcol = next((cols[c] for c in cols if c.startswith("temps") or c.startswith("time")), None)
    out = pd.DataFrame()
    t = pd.to_numeric(raw[tcol], errors="coerce") if tcol else pd.Series(np.arange(len(raw)), dtype=float)
    for key, name in FLEX_MACHINES.items():
        col = cols.get(name.lower())
        if col is None:
            raise ValueError(f"Colonne « {name} » absente du CSV FlexSim (colonnes trouvées : {list(raw.columns)})")
        out[key] = pd.to_numeric(raw[col], errors="coerce").fillna(0).astype(int)
    out.index = t.round().astype(int)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    full = np.arange(int(out.index.min()), int(out.index.max()) + 1)
    return out.reindex(full).ffill().fillna(0).astype(int)


# --- Exemple au format FlexSim (même logique que le modèle du guide) ------------------

def sample_states(seconds=28800, seed=C.SEED + 5) -> pd.DataFrame:
    """Petite simulation à événements discrets de la ligne du guide, exportée comme le ferait FlexSim."""
    rng = np.random.default_rng(seed)
    arrivals, t = [], 0.0
    while True:
        t += rng.exponential(75)
        if t >= seconds:
            break
        arrivals.append(t)
    downs, t = [], 0.0
    while t < seconds:
        t += rng.exponential(3600)
        d = rng.exponential(300)
        downs.append((t, t + d))
        t += d

    def after_down(x):
        for a, b in downs:
            if a <= x < b:
                return b
        return x

    four_free = cnc_free = sold_free = 0.0
    busy = {k: [] for k in FLEX_MACHINES}
    for a in arrivals:
        s = max(a, four_free)
        four_free = s + 60
        busy["four"].append((s, four_free))
        s = after_down(max(four_free, cnc_free))
        e = s + rng.triangular(45, 60, 90)
        for da, db in downs:                       # une panne pendant l'usinage le prolonge
            if s <= da < e:
                e += db - da
        cnc_free = e
        busy["cnc"].append((s, e))
        busy["convoyeur"].append((e, e + 20))
        s = max(e + 20, sold_free)
        sold_free = s + rng.triangular(40, 55, 70)
        busy["soudage"].append((s, sold_free))
    out = pd.DataFrame(2, index=np.arange(seconds), columns=list(FLEX_MACHINES))
    for k, spans in busy.items():
        for s, e in spans:
            out.loc[int(s):min(int(e), seconds - 1), k] = 1
    for a, b in downs:
        out.loc[int(a):min(int(b), seconds - 1), "cnc"] = 3
    return out


def write_flexsim_csv(states: pd.DataFrame, path):
    df = states.rename(columns=FLEX_MACHINES)
    df.insert(0, "Temps", states.index.astype(float))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


# --- Signal électrique de l'atelier -------------------------------------------------

def auxiliary_loads(n, line_active, rng):
    """Compresseur (cycles liés à l'activité), éclairage (permanent), climatisation (cycles)."""
    comp, cvc = np.zeros(n), np.zeros(n)
    t, on = 0, False
    while t < n:
        dur = int(60 * (rng.uniform(3, 8) if not on else rng.uniform(2, 6)))
        on = not on
        if on:
            comp[t:t + dur] = rng.uniform(0.6, 0.9)
        t += dur
    comp *= line_active
    t, on = 0, False
    while t < n:
        dur = int(60 * (rng.uniform(10, 20) if not on else rng.uniform(5, 10)))
        on = not on
        if on:
            cvc[t:t + dur] = rng.uniform(0.6, 0.9)
        t += dur
    light = np.full(n, 0.9)
    return comp, light, cvc


def load_matrix(states: pd.DataFrame, rng):
    n = len(states)
    line_active = (states.values == 1).any(axis=1).astype(float)
    line_active = np.convolve(line_active, np.ones(600), "same") > 0          # le réseau d'air reste en charge 5 min
    comp, light, cvc = auxiliary_loads(n, line_active, rng)
    cols = {"compresseur": comp, "eclairage": light, "cvc": cvc}
    for k in FLEX_MACHINES:
        cols[k] = states[k].map(STATE_LOAD[k]).to_numpy()
    load = np.column_stack([cols[m] for m in CLASSES])
    # mise sous tension de l'atelier en début de poste : une machine toutes les 12 s
    for k in range(len(CLASSES)):
        load[:5 + 12 * k, k] = 0.0
    return load


# --- Désagrégation pour machines à plusieurs niveaux ------------------------------------

def power_levels():
    """Niveaux de puissance appris à l'installation (kW) : arrêt, attente, marche… de chaque machine."""
    lv = {m: [0.0, 0.75 * P_NOM[m]] for m in CLASSES}
    for k in FLEX_MACHINES:
        lv[k] = sorted({round(v * P_NOM[k], 3) for v in STATE_LOAD[k].values()})
    return lv


def disaggregate_levels(site, load, df, recognizer, rng):
    """Comme stream.disaggregate, mais chaque événement fait passer la machine reconnue d'un niveau
    de puissance à un autre : la transition retenue est celle dont l'écart de niveaux explique le
    mieux la marche mesurée, en privilégiant le niveau courant (robuste aux événements manqués)."""
    p = df["P_kW"].to_numpy()
    events, delta = detect_events(p)
    levels = power_levels()
    est = {m: 0.0 for m in CLASSES}
    est_power = np.zeros((len(p), len(CLASSES)))
    records = []
    for t in events:
        a, b = max(t - 2, 0), min(t + 2, len(load) - 1)
        diff = aggregate_waveform(site, load[b]) - aggregate_waveform(site, load[a])
        diff = diff + rng.normal(0, 0.02 * np.abs(diff).max() + 1e-6, size=diff.shape)
        wave = diff if delta[t] > 0 else -diff
        proba = recognizer.predict_proba([wave])[0]
        pred = CLASSES[int(proba.argmax())]
        lv = levels[pred]
        if pred in FLEX_MACHINES:
            pairs = [(x, y) for x in lv for y in lv if x != y]
            x, y = min(pairs, key=lambda q: abs((q[1] - q[0]) - delta[t]) + 0.3 * abs(q[0] - est[pred]))
            est[pred] = y
        else:
            est[pred] = abs(delta[t]) if delta[t] > 0 else 0.0
        dp = np.array([site[k].p_rated * (load[b, k] - load[a, k]) for k in range(len(CLASSES))])
        truth = CLASSES[int(np.abs(dp).argmax())] if np.abs(dp).max() > 1e-9 else "aucune"
        records.append({"t": int(t), "time": str(df["time"].iloc[t]), "direction": "marche" if delta[t] > 0 else "arrêt",
                        "delta_kW": float(delta[t]), "prediction": pred, "confiance": float(proba.max()),
                        "verite": truth, "correct": pred == truth, "simultane": int((np.abs(dp) > 0.5).sum() > 1)})
        est_power[t:] = [est[m] for m in CLASSES]
    return records, est_power


# --- Analyse ---------------------------------------------------------------------

def waste_analysis(states: pd.DataFrame, t0=pd.Timestamp(START)):
    hours = (t0 + pd.to_timedelta(states.index, unit="s"))
    price = np.array([C.tariff(h, m) for h, m in zip(hours.hour, hours.month)])
    rows, saved_total = [], {"kWh": 0.0, "TND": 0.0}
    for k in FLEX_MACHINES:
        s = states[k].to_numpy()
        p = np.vectorize(STATE_LOAD[k].get)(s) * P_NOM[k]                  # kW
        e_state = {STATE_NAMES[c]: float(p[s == c].sum() / 3600) for c in (1, 2, 3, 4)}
        # gain d'un arrêt automatique : toute attente au-delà de AUTO_STOP_S secondes (four : maintien réduit de moitié)
        idle = s == 2
        run = np.zeros(len(s), dtype=int)
        for i in range(1, len(s)):
            run[i] = run[i - 1] + 1 if idle[i] else 0
        cut = idle & (run > AUTO_STOP_S)
        factor = 0.5 if k == "four" else 1.0
        saved = p * cut * factor
        rows.append({
            "machine": k, "libelle": MACHINE_TYPES[k].label,
            "taux_marche_%": float(100 * (s == 1).mean()), "taux_attente_%": float(100 * (s == 2).mean()),
            "taux_panne_%": float(100 * (s == 3).mean()),
            "energie_totale_kWh": float(p.sum() / 3600), "energie_attente_kWh": e_state["attente"],
            "cout_attente_TND": float((p * (s == 2) * price).sum() / 3600),
            "co2_attente_kg": e_state["attente"] * C.EMISSION_FACTOR,
            "gain_arret_auto_kWh": float(saved.sum() / 3600), "gain_arret_auto_TND": float((saved * price).sum() / 3600),
        })
        saved_total["kWh"] += rows[-1]["gain_arret_auto_kWh"]
        saved_total["TND"] += rows[-1]["gain_arret_auto_TND"]
    tot_e = sum(r["energie_totale_kWh"] for r in rows)
    saved_total["%_energie_machines"] = 100 * saved_total["kWh"] / max(tot_e, 1e-9)
    saved_total["kg_CO2"] = saved_total["kWh"] * C.EMISSION_FACTOR
    return rows, saved_total


def run(csv_path=None, out_dir=C.ARTIFACTS, recognizer=None, log=print):
    if csv_path is None or not Path(csv_path).exists():
        csv_path = DATA / "flexsim_etats_exemple.csv"
        if not csv_path.exists():
            log("Aucun export FlexSim fourni : génération d'un exemple au format FlexSim…")
            write_flexsim_csv(sample_states(), csv_path)
    log(f"FlexSim : lecture de {csv_path}")
    states = read_states(csv_path)
    rng = np.random.default_rng(C.SEED + 6)
    site = build_site(rng)
    for inst in site:
        inst.p_rated = P_NOM[inst.mtype]
    load = load_matrix(states, rng)
    df = measure_stream(site, load, rng, start=START)
    rec = recognizer or Recognizer.load(out_dir / "gaf_cnn.pt")
    log(f"  {len(states)} s de production : désagrégation en cours…")
    records, est_power = disaggregate_levels(site, load, df, rec, rng)
    for k, m in enumerate(CLASSES):
        df[f"estime_{m}_kW"] = est_power[:, k]
    for k in FLEX_MACHINES:
        df[f"etat_{k}"] = states[k].to_numpy()
    metrics = evaluate(load, site, records, est_power)
    rows, saved = waste_analysis(states)
    log(f"  classification {metrics['classification_exactitude']:.3f}, précision énergétique "
        f"{metrics['precision_energetique']:.3f} ; énergie en attente "
        f"{sum(r['energie_attente_kWh'] for r in rows):.0f} kWh ; arrêt auto : -{saved['kWh']:.0f} kWh/poste")
    df.to_parquet(out_dir / "flexsim_stream.parquet")
    (out_dir / "flexsim_metrics.json").write_text(json.dumps(
        {"source": str(Path(csv_path).name), "duree_s": int(len(states)), "desagregation": metrics,
         "gaspillage": rows, "arret_auto": {"seuil_s": AUTO_STOP_S, **saved}, "hypotheses_charge": STATE_LOAD,
         "puissances_kW": P_NOM}, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "flexsim_events.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    return df, metrics, rows, saved


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)
