import json
d=json.load(open("results/e3_e4/bd3z_report.json"))
print("== BD3z - B (nested per unit)")
for k in sorted(d):
    e=d[k]
    if isinstance(e, dict) and "BD3z_minus_B" in e:
        v=e["BD3z_minus_B"]; print("%-10s %+.6f [%+.6f, %+.6f]"%(k,v["point"],v["ci95"][0],v["ci95"][1]))
print("== BD3 - B (nested per unit)")
for k in sorted(d):
    e=d[k]
    if isinstance(e, dict) and "BD3_minus_B" in e:
        v=e["BD3_minus_B"]; print("%-10s %+.6f [%+.6f, %+.6f]"%(k,v["point"],v["ci95"][0],v["ci95"][1]))
print("== per-readout-head L512-L128 deltas (BD3z)")
for seed in (0,1,2):
    a=d["s%d/l128"%seed]["BD3z"]["heads"]; b=d["s%d/l512"%seed]["BD3z"]["heads"]
    print("seed",seed,"heads l128",a,"l512",b,"deltas",[round(y-x,6) for x,y in zip(a,b)])
print("== per-readout-head L512-L128 deltas (B)")
for seed in (0,1,2):
    a=d["s%d/l128"%seed]["B"]["heads"]; b=d["s%d/l512"%seed]["B"]["heads"]
    print("seed",seed,"deltas",[round(y-x,6) for x,y in zip(a,b)])
