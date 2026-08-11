import json, os
import numpy as np
import pytest

P=("amber","harbor","juniper")
TOL_D=.006
TOL_ES=1000.0

@pytest.fixture(scope="module")
def doc():
    path="/app/credit_tail_report.json"
    assert os.path.isfile(path),f"{path} was not produced"
    with open(path) as f: value=json.load(f)
    assert isinstance(value,dict)
    return value

@pytest.fixture(scope="module")
def truth():
    z=np.load("/tests/truth/credit_truth.npz")
    return {str(p):(float(d),float(e)) for p,d,e in zip(z["policy"],z["default_probability"],z["expected_shortfall"])}

def number(value,where):
    assert not isinstance(value,bool),f"{where} must be numeric"
    try: result=float(value)
    except: pytest.fail(f"{where} must be numeric")
    assert np.isfinite(result),f"{where} must be finite"
    return result

def test_schema(doc):
    for key in ("default_probability_18m","expected_shortfall_usd"):
        assert isinstance(doc.get(key),dict)
        assert set(doc[key])==set(P)
    assert doc.get("lowest_tail_policy") in P

@pytest.mark.parametrize("policy",P)
def test_default(doc,truth,policy):
    assert abs(number(doc["default_probability_18m"][policy],policy)-truth[policy][0])<=TOL_D

@pytest.mark.parametrize("policy",P)
def test_shortfall(doc,truth,policy):
    assert abs(number(doc["expected_shortfall_usd"][policy],policy)-truth[policy][1])<=TOL_ES

def test_winner(doc,truth):
    assert doc["lowest_tail_policy"]==min(P,key=lambda p:truth[p][1])
