import time
def read():
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    return v[3] + v[4], sum(v)
i1, t1 = read(); time.sleep(5.0); i2, t2 = read()
print("%.2f" % (100.0 * (i2 - i1) / max(1.0, (t2 - t1))))
