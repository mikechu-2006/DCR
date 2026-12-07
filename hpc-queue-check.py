#!/usr/bin/env python3
"""hpc-queue-check - Slurm 队列概况 + 典型作业预计启动时间
用法: hpc-queue-check                 # 所有分区
      hpc-queue-check i64m512ue ...   # 指定分区
说明: 预计时间来自 Slurm 的保守估计(等价于 sbatch --test-only), 不会真的提交作业。
"""
import subprocess, sys, re, os, datetime

SB = "/opt/slurm/bin/"
ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin:/opt/slurm/bin", "HOME": os.environ.get("HOME", "")}

def run(*args, timeout=30):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout, env=ENV).stdout
    except Exception:
        return ""

def num(s, key):
    x = re.search(r'(?:^|,)' + key + r'=(\d+)', s)
    return int(x.group(1)) if x else 0

def main():
    raw = [l for l in run(SB + "sinfo", "-h", "-o", "%P").splitlines() if l.strip()]
    default = next((l.rstrip("*") for l in raw if l.endswith("*")), None)
    parts = sorted(set(l.strip().rstrip("*") for l in raw))
    if len(sys.argv) > 1:
        parts = [p for p in parts if p in sys.argv[1:]] or sys.argv[1:]

    agg = {}
    for line in run(SB + "scontrol", "show", "node", "-o").splitlines():
        m = dict(re.findall(r'(\w+)=(\S+)', line))
        if "NodeName" not in m:
            continue
        gt, ga = num(m.get("CfgTRES", ""), "gres/gpu"), num(m.get("AllocTRES", ""), "gres/gpu")
        for p in m.get("Partitions", "").split(","):
            if p:
                a = agg.setdefault(p, [0, 0, 0])
                a[0] += 1; a[1] += gt; a[2] += ga

    now = datetime.datetime.now()
    rows = []
    for p in parts:
        info = [l for l in run(SB + "sinfo", "-p", p, "-h", "-o", "%D|%l|%G").splitlines() if l.strip()]
        if not info:
            continue
        gline = next((l for l in info if "gpu:" in l), info[0])
        _, tl, gres = gline.split("|")
        gm = re.search(r'gpu:([a-z0-9]+):', gres)
        gtype = gm.group(1) if gm else "-"
        n, gtot, galloc = agg.get(p, [0, 0, 0])
        nr = len([x for x in run(SB + "squeue", "-h", "-p", p, "-t", "R", "-o", "%i").splitlines() if x.strip()])
        npd = len([x for x in run(SB + "squeue", "-h", "-p", p, "-t", "PD", "-o", "%i").splitlines() if x.strip()])
        args = [SB + "sbatch", "--test-only", "-p", p, "-N1", "-n8"]
        if gm:
            args.append("--gres=gpu:1")
        args += ["-t", "0:20:00" if tl == "30:00" else "4:00:00", "--wrap=sleep 5"]
        try:
            pr = subprocess.run(args, capture_output=True, text=True, timeout=20, env=ENV)
            out = (pr.stdout + pr.stderr).strip()
        except Exception:
            out = "timeout"
        m = re.search(r'to start at (\S+)', out)
        if m:
            st = datetime.datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S")
            secs = max(0, int((st - now).total_seconds()))
            if secs < 3600:
                wait = f"{secs // 60}分"
            elif secs < 86400:
                wait = f"{secs / 3600:.1f}小时"
            else:
                wait = f"{secs / 86400:.1f}天"
            est = f"{m.group(1).replace('T', ' ')}  约{wait}"
        elif "exactly '--gres=gpu:8'" in out:
            est = "需 --gres=gpu:8"
        elif "Invalid qos" in out:
            est = "QOS 受限(租用分区)"
        else:
            est = (out.splitlines()[0][:45] if out else "?")
        rows.append((p, n, gtype, gtot, galloc, nr, npd, tl, est))

    print(f"当前时间: {now:%Y-%m-%d %H:%M}   默认分区: {default or '-'}")
    print()
    print(f"{'分区':<20}{'节点':>4}{'型号':>6}{'GPU总':>6}{'GPU用':>6}{'运行':>6}{'排队':>6}  {'时限':<10} 典型作业预计启动")
    print("-" * 132)
    for r in rows:
        p, n, gtype, gtot, galloc, nr, npd, tl, est = r
        star = "*" if p == default else " "
        print(f"{p:<19}{star}{n:>4}{gtype:>6}{gtot:>6}{galloc:>6}{nr:>6}{npd:>6}  {tl:<10} {est}")

if __name__ == "__main__":
    main()
