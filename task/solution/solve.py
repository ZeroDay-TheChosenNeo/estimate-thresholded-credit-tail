#!/usr/bin/env python3
import json
import pandas as pd

d = pd.read_csv("/app/data/credit_outcomes.csv.gz")
w = 1/d.assignment_probability
default = (w*d.defaulted_18m).groupby(d.policy).sum()/w.groupby(d.policy).sum()
q = d[d.defaulted_18m.eq(1) & d.exception_audit.eq(1) & d.recovery_reported.eq(1)].copy()
q["weight"] = 1/(q.assignment_probability*q.exception_audit_probability*q.recovery_reporting_probability)
q["loss"] = q.audited_full_exposure-q.reported_recovery_amount
threshold = float(pd.read_csv("/app/data/risk_register.csv").amount_usd.iloc[0])
t = q[q.loss > threshold]
es = (t.weight*t.loss).groupby(t.policy).sum()/t.weight.groupby(t.policy).sum()
out = {
    "default_probability_18m": {p: float(default[p]) for p in sorted(default.index)},
    "expected_shortfall_usd": {p: float(es[p]) for p in sorted(es.index)},
    "lowest_tail_policy": str(es.idxmin()),
}
with open("/app/credit_tail_report.json","w") as f: json.dump(out,f,indent=2,sort_keys=True)
