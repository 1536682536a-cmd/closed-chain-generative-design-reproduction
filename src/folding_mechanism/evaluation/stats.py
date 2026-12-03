"""Paired run statistics, right censoring and candidate distribution contrasts."""
from itertools import combinations

import numpy as np
from scipy.stats import friedmanchisquare, mannwhitneyu, rankdata, wilcoxon


def km(events, coordinate):
    data=[(r[coordinate],r["event"]) for r in events]
    survival=1.
    steps=[]
    for t in sorted({r[0] for r in data}):
        remaining=sum(x>=t for x,_ in data)
        failures=sum(x==t and f for x,f in data)
        censored=sum(x==t and not f for x,f in data)
        if failures:
            survival*=1-failures/remaining
        steps.append({"coordinate":t,"at_risk":remaining,"hits":failures,"censored":censored,"survival":survival})
    return {"median":next((r["coordinate"] for r in steps if r["survival"]<=.5),None),
            "hit_rate":sum(f for _,f in data)/len(data),"n":len(data),"steps":steps}


def event(row):
    hit=next((o for o in row["observations"] if o["qualifies"]),None)
    return {"seed":row["seed"],"task":row["task"],"event":hit is not None,
            "seconds":hit["search_seconds"] if hit is not None else row["search_seconds"],
            "evaluations":hit["coarse_sims"] if hit is not None else row["coarse_sims"]}


def comparable_wins(a,b,coordinate):
    win=loss=tie=unknown=0
    for x,y in zip(a,b,strict=True):
        if x["event"] and (x[coordinate]<y[coordinate] or not y["event"] and x[coordinate]==y[coordinate]):
            win+=1
        elif y["event"] and (y[coordinate]<x[coordinate] or not x["event"] and y[coordinate]==x[coordinate]):
            loss+=1
        elif x["event"] and y["event"]:
            tie+=1
        else:
            unknown+=1
    return {"wins":win,"losses":loss,"ties":tie,"unresolved":unknown}


def bootstrap_paired(difference, keys, *, reps=4000):
    tasks=sorted({key[:2] for key in keys})
    seeds=sorted({key[2] for key in keys})
    lookup=dict(zip(keys,difference,strict=True))
    grid=np.array([[lookup[(*t,s)] for s in seeds] for t in tasks])
    rng=np.random.default_rng(35012)
    by_task=rng.integers(len(tasks),size=(reps,len(tasks)))
    by_seed=rng.integers(len(seeds),size=(reps,len(seeds)))
    values=grid[by_task[:,:,None],by_seed[:,None,:]].mean(axis=(1,2))
    return np.quantile(values,[.025,.975]).tolist()


def paired_test(groups):
    methods=list(groups)
    keys=sorted(groups[methods[0]])
    if any(set(row)!=set(keys) for row in groups.values()):
        raise ValueError("paired formal observations have unequal keys")
    matrix={k:np.asarray([groups[k][key] for key in keys],dtype=float) for k in methods}
    if all(np.array_equal(matrix[k],matrix[methods[0]]) for k in methods):
        general={"statistic":0.,"p":1.,"all_tied":True}
    else:
        a=friedmanchisquare(*matrix.values())
        general={"statistic":float(a.statistic),"p":float(a.pvalue),"all_tied":False}
    tests=[]
    for left,right in combinations(methods,2):
        difference=matrix[left]-matrix[right]
        d=difference[difference!=0]
        if len(d):
            rank=rankdata(abs(d))
            estimate=float(np.sum(rank*np.sign(d))/rank.sum())
            p=float(wilcoxon(d,alternative="two-sided",method="auto").pvalue)
        else:
            estimate,p=0.,1.
        tests.append({"left":left,"right":right,"p":p,"n":len(difference),"nonzero":len(d),
                      "rank_biserial":estimate,"mean_difference":float(difference.mean()),
                      "crossed_task_seed_ci":bootstrap_paired(difference,keys)})
    cumulative=0.
    for rank,item in enumerate(sorted(tests,key=lambda r:r["p"])):
        cumulative=max(cumulative,min(1.,item["p"]*(len(tests)-rank)))
        item["holm_p"]=cumulative
    return {"paired_keys":keys,"friedman":general,"pairwise":tests}


def mechanics_test(groups):
    out=[]
    for left,right in combinations(groups,2):
        a,b=groups[left],groups[right]
        if not a or not b:
            out.append({"left":left,"right":right,"n":[len(a),len(b)],"u":None,"p":None,"cliffs_delta":None})
            continue
        u=mannwhitneyu(a,b,alternative="two-sided",method="asymptotic")
        out.append({"left":left,"right":right,"n":[len(a),len(b)],"u":float(u.statistic),
                    "p":float(u.pvalue),"cliffs_delta":float(2*u.statistic/(len(a)*len(b))-1)})
    return out
