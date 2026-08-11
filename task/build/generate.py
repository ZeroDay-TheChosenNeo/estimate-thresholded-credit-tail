#!/usr/bin/env python3
"""Generate a deterministic credit-policy log and independent target truth."""
from pathlib import Path
import gzip, io, sys, zipfile
import numpy as np
import pandas as pd

SEED = 731904
N = 420_000
TRUTH_N = 6_000_000
POLICIES = np.array(["amber", "harbor", "juniper"])
THRESHOLD = 14_000.0

def sig(x):
    return 1.0 / (1.0 + np.exp(-x))

def contexts(rng, n):
    risk = np.clip(rng.normal(0, 1, n), -2.8, 3.0)
    income = np.exp(rng.normal(3.72 - .16*risk, .42, n))
    macro = rng.binomial(1, sig(-1.55 + .22*risk), n)
    sector = rng.integers(0, 4, n)
    tenure = np.clip(rng.gamma(2.2, 2.0, n), .05, 18)
    return risk, income, macro, sector, tenure

def assignment_probs(x):
    risk, income, macro, sector, tenure = x
    scores = np.c_[
        .43*risk - .22*macro + .12*(sector == 0),
        -1.30*risk + .18*macro + .16*(sector == 2),
        .38*risk + .11*(tenure > 4) - .12*(sector == 1),
    ]
    scores -= scores.max(1)[:, None]
    p = np.exp(scores); p /= p.sum(1)[:, None]
    return .64*p + .36/3

def draw_actions(rng, p):
    return (rng.random(len(p))[:, None] > np.cumsum(p, axis=1)).sum(1)

def potential(rng, x, a):
    risk, income, macro, sector, tenure = x
    sec = np.array([-.10, .13, .28, -.04])[sector]
    exposure = np.exp(rng.normal(
        9.66 + .23*risk + .24*np.log(income/40) + .20*macro + sec
        + np.choose(a, [.08, .20, -.06]), .43, len(a)))
    limit = (np.choose(a, [18_500., 15_500., 25_500.])
             * np.exp(.15*np.log(income/40) - .11*risk))
    default_p = sig(-2.43 + .86*risk + .54*macro + .13*(sector == 2)
                    - .08*tenure + np.choose(a, [-.05, .18, -.42]))
    default = rng.random(len(a)) < default_p
    rec_mean = sig(.28 - .55*risk - .25*macro + .06*tenure
                   + np.choose(a, [.02, -.22, .55]))
    concentration = 8.0
    recovery_fraction = rng.beta(rec_mean*concentration,
                                 (1-rec_mean)*concentration)
    loss = default * exposure * (1-recovery_fraction)
    return exposure, limit, default_p, default, recovery_fraction, loss

def fixed_gzip_csv(df, path):
    raw = df.to_csv(index=False, float_format="%.9g").encode()
    with open(path, "wb") as f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=f,
                           compresslevel=9, mtime=0) as z:
            z.write(raw)

def fixed_npz(path, arrays):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for key, value in arrays.items():
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asarray(value), allow_pickle=False)
            info = zipfile.ZipInfo(key + ".npy", (2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, buf.getvalue())

def build(data_dir, truth_dir):
    rng = np.random.default_rng(SEED)
    x = contexts(rng, N)
    ap = assignment_probs(x)
    a = draw_actions(rng, ap)
    exposure, limit, default_p, default, rec_frac, loss = potential(rng, x, a)
    booked = np.minimum(exposure, limit)
    hit = exposure > limit
    audit_p = sig(-1.02 + .95*hit + .42*x[0] + .24*x[2]
                  + np.choose(a, [-.04, .10, -.08]))
    audit = rng.random(N) < audit_p
    report_p = sig(.05 - .80*x[0] - .38*x[2] + .90*rec_frac
                   + np.choose(a, [.04, -.15, .10]))
    reported = default & (rng.random(N) < report_p)
    df = pd.DataFrame({
        "application_id": np.arange(700_000, 700_000+N),
        "risk_score": np.round(x[0], 6),
        "annual_income_k": np.round(x[1], 6),
        "macro_stress": x[2],
        "sector_code": x[3],
        "customer_tenure_years": np.round(x[4], 6),
        "policy": POLICIES[a],
        "assignment_probability": ap[np.arange(N), a],
        "credit_limit": np.round(limit, 6),
        "booked_exposure": np.round(booked, 6),
        "limit_hit": hit.astype(int),
        "defaulted_18m": default.astype(int),
        "exception_audit": audit.astype(int),
        "exception_audit_probability": audit_p,
        "audited_full_exposure": np.where(audit, exposure, np.nan),
        "recovery_reported": reported.astype(int),
        "recovery_reporting_probability": np.where(default, report_p, np.nan),
        "reported_recovery_amount": np.where(reported, exposure*rec_frac, np.nan),
    })
    data_dir.mkdir(parents=True, exist_ok=True)
    fixed_gzip_csv(df, data_dir / "credit_outcomes.csv.gz")
    pd.DataFrame({
        "policy": POLICIES,
        "policy_label": ["balanced review", "compact limits", "enhanced monitoring"],
    }).to_csv(data_dir / "policy_registry.csv", index=False)
    pd.DataFrame({
        "metric": ["loss_tail_threshold"],
        "amount_usd": [THRESHOLD],
        "horizon_months": [18],
    }).to_csv(data_dir / "risk_register.csv", index=False)

    # Independent population and RNG stream; no row from the released log is reused.
    rt = np.random.default_rng(SEED + 2903)
    defaults = np.zeros(3); tail_sum = np.zeros(3); tail_n = np.zeros(3)
    done = 0
    while done < TRUTH_N:
        n = min(250_000, TRUTH_N-done)
        xx = contexts(rt, n)
        for j in range(3):
            aa = np.full(n, j)
            _, _, _, de, _, lo = potential(rt, xx, aa)
            defaults[j] += de.sum()
            use = lo > THRESHOLD
            tail_sum[j] += lo[use].sum(); tail_n[j] += use.sum()
        done += n
    default_rate = defaults/TRUTH_N
    expected_shortfall = tail_sum/tail_n
    truth_dir.mkdir(parents=True, exist_ok=True)
    fixed_npz(truth_dir / "credit_truth.npz", {
        "policy": POLICIES,
        "default_probability": default_rate,
        "expected_shortfall": expected_shortfall,
        "tail_probability": tail_n/TRUTH_N,
        "threshold": np.array(THRESHOLD),
        "population_size": np.array(TRUTH_N),
    })
    print("rows", len(df), "audit", audit.mean(), "recovery", reported[default].mean())
    print(dict(zip(POLICIES, zip(default_rate, expected_shortfall, tail_n/TRUTH_N))))

if __name__ == "__main__":
    root = Path(__file__).parents[1]
    build(Path(sys.argv[1]) if len(sys.argv)>1 else root/"environment/data",
          Path(sys.argv[2]) if len(sys.argv)>2 else root/"tests/truth")
