import re, ast, csv, sys
rows=[]; cost=[]
for line in open(sys.argv[1], encoding='utf-8', errors='replace'):
    m=re.match(r"^\s*\d+(?:\.\d+)?s\s+\d+\s+(\[.*\])\s*$", line)
    if not m: continue
    try: v=ast.literal_eval(m.group(1).replace("nan","None"))
    except Exception: continue
    if len(v)==7 and v[1] in ('vggface2','casia'): rows.append(v)
    elif len(v)==7 and isinstance(v[1],int): cost.append(v)
with open('external_all.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['dataset','recognizer','condition','AUC','TAR_at_FAR1pct','EER','acc_10fold']); w.writerows(rows)
with open('cost_v17.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['method','params','flops_64','ms_gpu','ms_cpu','power_w','note']); w.writerows(cost)
print(len(rows),len(cost))
import collections
c=collections.Counter((r[0],r[1]) for r in rows); print(sorted(c.items()))
