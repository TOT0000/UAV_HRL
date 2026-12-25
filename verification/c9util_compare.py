"""5-snapshot paired comparison of runs. usage: c9util_compare.py "EP EP ..." NEW_PREFIX OTHER_PREFIX..."""
import csv,json,os,re,sys,glob,numpy as np
csv.field_size_limit(2**31-1)
EPS=[int(x) for x in sys.argv[1].split()]; P=sys.argv[2:]
def rows(p,e,k="actor"):
    t=open(f"eval_logs/{p}_ep{e}_{k}_diag.log",encoding="utf-8",errors="replace").read(); m=re.findall(r'"evaluation_directory": "([^"]+)"',t)
    if not m: m=re.findall(r"No such file or directory: '(.+?eval-[0-9TZ]+-[0-9a-f]+)",t)   # scenarios done; a later file hit the path limit
    d=json.loads('"'+m[-1]+'"').removeprefix("\\\\?\\")
    r=sorted(csv.DictReader(open(d+"/per_episode.csv",encoding="utf-8")),key=lambda x:x["scenario_id"]); s={"True":0,"False":0}
    for x in csv.DictReader(open(d+"/hol_blocking_events.csv",encoding="utf-8")):
        if float(x["duration_seconds"])>.25: s[x["no_physical_gs_path"]]=s.get(x["no_physical_gs_path"],0)+float(x["duration_seconds"])
    return r,s
K={"EE":("energy_efficiency_mbit_per_j",1e6),"DVP%":("delay_violation_probability",100),"FOVraw":("fov_generated_raw_bits",1e-6),"deliv":("total_all_useful_mbits",1),"energy":("total_mobility_energy_j",1e-6)}
A={}
for p in P:
    S=[rows(p,e) for e in EPS]; A[p]={k:np.array([[float(x[c] or 0)*f for x in r] for r,_ in S]) for k,(c,f) in K.items()}
    c9=100*sum(float(x["c9_violated_pair_count"]) for r,_ in S for x in r)/sum(float(x["c9_violated_pair_count"])+float(x["c9_satisfied_pair_count"]) for r,_ in S for x in r)
    kb=sum(float(x["fov_generated_raw_bits"]) for r,_ in S for x in r)/sum(float(x["fov_generated_packets"]) for r,_ in S for x in r)/1e3
    print("%-9s"%p,"  ".join("%s %.2f"%(k,v.mean()) for k,v in A[p].items()),"| kbit/pkt %.1f C9viol %.2f%% noPath %.0f s blocked %.0f s"%(kb,c9,np.mean([s["True"] for _,s in S]),np.mean([s["False"] for _,s in S])))
    print("          per snapshot EE",np.round(A[p]["EE"].mean(1),1),"DVP",np.round(A[p]["DVP%"].mean(1),2),"FOV",np.round(A[p]["FOVraw"].mean(1)),"energy",np.round(A[p]["energy"].mean(1),3))
for q in P[1:]:
    print(P[0],"minus",q,"  ".join("%s %+.2f (SE %.2f, higher %d/10)"%(k,d.mean(),d.std(ddof=1)/len(d)**.5,(d>0).sum()) for k in K for d in [A[P[0]][k].mean(0)-A[q][k].mean(0)]))
