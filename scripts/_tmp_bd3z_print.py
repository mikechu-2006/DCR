import json
d=json.load(open("results/e3_e4/bd3z_report.json"))
arms=("B","BD3z","BD3","A")
print("== test records (ensemble; head SD over 3 readout seeds)")
for k in sorted(d):
    if k.count("/")==1 and not k.endswith("_minus_B") and "l512_minus" not in k:
        e=d[k]; row={}
        for a in arms:
            if a in e: row[a]=(e[a]["test"], e[a]["head_sd"], e[a]["heads"])
        print(k, row)
print("== BD3z - B")
for k in sorted(d):
    if k.endswith("BD3z_minus_B"):
        v=d[k]; print(k, "%+.6f [%+.6f, %+.6f]"%(v["point"],v["ci95"][0],v["ci95"][1]))
print("== BD3 - B")
for k in sorted(d):
    if k.endswith("BD3_minus_B"):
        v=d[k]; print(k, "%+.6f [%+.6f, %+.6f]"%(v["point"],v["ci95"][0],v["ci95"][1]))
print("== L512 - L128 (per pretraining seed)")
for k in sorted(d):
    if "l512_minus_l128" in k:
        v=d[k]; print(k, "%+.6f [%+.6f, %+.6f]"%(v["point"],v["ci95"][0],v["ci95"][1]))
