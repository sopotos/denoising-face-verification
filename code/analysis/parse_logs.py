import re, json, sys
import os
U=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','logs')+os.sep
def lines(fn):
    out=[]
    for l in open(U+fn,encoding='utf-8',errors='ignore'):
        l=l.rstrip('\n')
        m=re.match(r'^\s*[\d.]+s\s+\d+\s?(.*)$',l)
        out.append(m.group(1) if m else l)
    return out
L=lines('run_v18b_full_rerun.log')
D={'main':{},'contrasts':{},'grid':{},'noise':{},'noise_contrasts':{},'ext':{}}
def fl(x):
    return float(x)
i=0
while i<len(L):
    s=L[i]
    m=re.match(r'\[v18:main:(\w+)\] AUC / TAR@FAR1% / EER',s)
    if m:
        k=m.group(1); i+=2; rows={}
        while i<len(L) and L[i].strip():
            p=L[i].split()
            rows[p[0]]=dict(auc=fl(p[1]),lo=fl(p[2]),hi=fl(p[3]),tar=fl(p[4]),eer=fl(p[5])); i+=1
        D['main'][k]=rows; continue
    m=re.match(r'\[v18:main:(\w+)\] contrastes apparies',s)
    if m:
        k=m.group(1); i+=2; rows=[]
        while i<len(L) and re.match(r'^\S+\s+\S+\s+[-\d.]+\s',L[i]) and not L[i].startswith('['):
            p=L[i].split()
            if len(p)<10: break
            rows.append(dict(A=p[0],B=p[1],d=fl(p[2]),lo=fl(p[3]),hi=fl(p[4]),p=fl(p[5]),clo=fl(p[6]),chi=fl(p[7]),pholm=fl(p[8]),robust=p[9]=='True')); i+=1
        D['contrasts'][k]=rows; continue
    m=re.match(r'\[v18:grille:(\w+)\] grille classique',s)
    if m:
        k=m.group(1); i+=2; rows=[]
        while i<len(L) and L[i].strip() and not L[i].startswith('['):
            p=L[i].split(); rows.append(dict(cfg=p[0],scen=p[1],val=fl(p[2]),lfw=fl(p[3]),sel=p[4]=='True',best=p[5]=='True')); i+=1
        D['grid'][k]=rows; continue
    m=re.match(r'\[v18:bruit:(\w+)\] AUC par modele de bruit',s)
    if m:
        k=m.group(1); hdr=L[i+1].split()[1:]; i+=3; rows={}
        while i<len(L) and L[i].strip():
            p=L[i].split(); rows[p[0]]={h:fl(v) for h,v in zip(hdr,p[1:])}; i+=1
        D['noise'][k]=rows; continue
    m=re.match(r'\[v18:bruit:(\w+)\] contrastes apparies',s)
    if m:
        k=m.group(1); i+=2; rows=[]
        while i<len(L) and L[i].strip() and not L[i].startswith('['):
            p=L[i].split()
            if len(p)<9: break
            rows.append(dict(noise=p[0],A=p[1],B=p[2],d=fl(p[3]),lo=fl(p[4]),hi=fl(p[5]),pholm=fl(p[7]),sig=p[8]=='True')); i+=1
        D['noise_contrasts'][k]=rows; continue
    m=re.match(r'\[v18:ext:(\w+)\]$',s)
    if m:
        ds=m.group(1); i+=2; rows={}
        while i<len(L) and L[i].strip() and not L[i].startswith('['):
            p=L[i].split(); rows.setdefault(p[1],{})[p[2]]=dict(auc=fl(p[3]),lo=fl(p[4]),hi=fl(p[5]),tar=fl(p[6]),eer=fl(p[7])); i+=1
        D['ext'][ds]=rows; continue
    i+=1
# v19
V=lines('run_v19_training_seeds.log'); D['v19']={}
i=0
while i<len(V):
    m=re.match(r'\[v19:(\w+)\] AUC LFW',V[i])
    if m:
        k=m.group(1); i+=2; r={}
        while i<len(V) and V[i].strip():
            p=V[i].split(); r[p[0]]=dict(n=int(p[1]),mean=fl(p[2]),sd=None if p[3]=='NaN' else fl(p[3]),mn=fl(p[4]),mx=fl(p[5])); i+=1
        D['v19'].setdefault(k,{})['auc']=r; continue
    m=re.match(r'\[v19:(\w+)\] difference mediane',V[i])
    if m:
        k=m.group(1); i+=3; r={}
        while i<len(V) and re.match(r'^(dncnn|nafnet)_s\d',V[i]):
            p=V[i].split(); r[p[0]]=dict(mean=fl(p[1]),mn=fl(p[2]),mx=fl(p[3]),n=int(p[4]),net_better=int(float(p[5])),med_better=int(float(p[6]))); i+=1
        D['v19'].setdefault(k,{})['diff']=r; continue
    i+=1
json.dump(D,open(os.path.join(U,'..','results','summary_all_results.json'),'w'),indent=1)
print({k:(list(v.keys()) if isinstance(v,dict) else len(v)) for k,v in D.items()})
print({k:len(v) for k,v in D['contrasts'].items()}, {k:len(v) for k,v in D['noise_contrasts'].items()}, {k:len(v) for k,v in D['grid'].items()})
print(D['v19'].keys(), {k:list(v.keys()) for k,v in D['v19'].items()})
print({k:list(v.keys()) for k,v in D['ext'].items()})
