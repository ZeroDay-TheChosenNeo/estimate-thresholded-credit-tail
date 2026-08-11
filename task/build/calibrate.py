#!/usr/bin/env python3
"""Print identified estimates and calibrated, tempting alternatives."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
D = pd.read_csv(ROOT/"environment/data/credit_outcomes.csv.gz")
Z = np.load(ROOT/"tests/truth/credit_truth.npz")
P = tuple(str(x) for x in Z["policy"])
TRUTH = {p: (float(a), float(b)) for p,a,b in zip(P,Z["default_probability"],Z["expected_shortfall"])}
TH = float(Z["threshold"])

def route(policy=True, audit=True, reporting=True, full=True, complete=False, ht=False):
    w = pd.Series(np.ones(len(D)), index=D.index)
    if policy: w /= D.assignment_probability
    default_num = (w*D.defaulted_18m).groupby(D.policy).sum()
    default_den = ({p: len(D) for p in P} if ht else w.groupby(D.policy).sum())
    q = D[D.defaulted_18m.eq(1)].copy()
    if complete: q = q[q.exception_audit.eq(1) & q.recovery_reported.eq(1)].copy()
    else: q = q[q.exception_audit.eq(1) & q.recovery_reported.eq(1)].copy()
    wt = pd.Series(np.ones(len(q)), index=q.index)
    if policy: wt /= q.assignment_probability
    if audit: wt /= q.exception_audit_probability
    if reporting: wt /= q.recovery_reporting_probability
    exposure = q.audited_full_exposure if full else q.booked_exposure
    recovery = q.reported_recovery_amount
    if not full:
        recovery = recovery * (q.booked_exposure/q.audited_full_exposure)
    loss = exposure-recovery
    tail = loss > TH
    es = (wt[tail]*loss[tail]).groupby(q.loc[tail,"policy"]).sum() / wt[tail].groupby(q.loc[tail,"policy"]).sum()
    return {p: (default_num[p]/default_den[p], es[p]) for p in P}

routes = {
    "identified_hajek": route(),
    "identified_ht_default": route(ht=True),
    "raw_policy_groups": route(False,False,False),
    "complete_cases": route(True,False,False,True,True),
    "no_policy_standardization": route(False,True,True),
    "no_recovery_adjustment": route(True,True,False),
    "booked_exposure_tail": route(True,True,True,False),
    "booked_complete_cases": route(False,False,False,False,True),
}
for name, values in routes.items():
    err_d=max(abs(values[p][0]-TRUTH[p][0]) for p in P)
    err_e=max(abs(values[p][1]-TRUTH[p][1]) for p in P)
    winner=min(P,key=lambda p: values[p][1])
    print(name, {p:(round(values[p][0],5),round(values[p][1],1)) for p in P},
          "errors",round(err_d,5),round(err_e,1),"winner",winner)
