import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

N=100_000
MAXLEN=10_000
SEED=20261214
CUSUM_K=0.50
CUSUM_H=4.778258323889
EWMA_LAMBDA=0.10
EWMA_L=2.712145423889

def draw_observations(rng, size, distribution):
    if distribution == "normal":
        return rng.standard_normal(size)
    if distribution == "t5":
        # Student t with 5 degrees of freedom, rescaled to unit variance.
        return rng.standard_t(5, size=size) / np.sqrt(5.0 / 3.0)
    raise ValueError(f"Unknown distribution: {distribution}")

def simulate(method,nrep,maxlen,shift=0.0,params=None,seed=123,distribution="normal"):
    rng=np.random.default_rng(seed)
    active=np.ones(nrep,dtype=bool)
    rl=np.full(nrep,maxlen+1,dtype=np.int32)
    if method=="shewhart":
        for t in range(1,maxlen+1):
            ix=np.flatnonzero(active); z=draw_observations(rng,len(ix),distribution)+shift
            hit=np.abs(z)>3.0; rl[ix[hit]]=t; active[ix[hit]]=False
            if not active.any(): break
    elif method=="cusum":
        k,h=params; cp=np.zeros(nrep); cm=np.zeros(nrep)
        for t in range(1,maxlen+1):
            ix=np.flatnonzero(active); z=draw_observations(rng,len(ix),distribution)+shift
            cp[ix]=np.maximum(0,cp[ix]+z-k); cm[ix]=np.maximum(0,cm[ix]-z-k)
            hit=(cp[ix]>h)|(cm[ix]>h); rl[ix[hit]]=t; active[ix[hit]]=False
            if not active.any(): break
    elif method=="ewma":
        lam,L=params; e=np.zeros(nrep)
        for t in range(1,maxlen+1):
            ix=np.flatnonzero(active); z=draw_observations(rng,len(ix),distribution)+shift
            e[ix]=lam*z+(1-lam)*e[ix]
            lim=L*np.sqrt(lam/(2-lam)*(1-(1-lam)**(2*t)))
            hit=np.abs(e[ix])>lim; rl[ix[hit]]=t; active[ix[hit]]=False
            if not active.any(): break
    if np.any(rl>maxlen): raise RuntimeError("Increase MAXLEN; censored runs found.")
    return rl

def summarize(x):
    x=np.asarray(x,dtype=float)
    return x.mean(),1.96*x.std(ddof=1)/np.sqrt(len(x))

def main():
    methods=[("Shewhart","shewhart",None),
             ("CUSUM","cusum",(CUSUM_K,CUSUM_H)),
             ("EWMA","ewma",(EWMA_LAMBDA,EWMA_L))]
    rows=[]
    for shift in [0,.25,.5,1,2,3]:
        for name,method,params in methods:
            seed=SEED if shift==0 else SEED+int(shift*1000)
            x=simulate(method,N,MAXLEN,shift,params,seed)
            mean,ci=summarize(x)
            rows.append(dict(Method=name,Shift_sigma=shift,ARL=mean,
                             CI95_halfwidth=ci,N=N))
    out=pd.DataFrame(rows)
    out.to_csv("main_results.csv",index=False)
    shew=out[(out.Method=="Shewhart")&(out.Shift_sigma>0)].set_index("Shift_sigma")
    reductions=[]
    for shift in [0.25,0.5,1,2,3]:
        base=float(shew.loc[shift,"ARL"])
        for method in ["CUSUM","EWMA"]:
            value=float(out[(out.Method==method)&(out.Shift_sigma==shift)].ARL.iloc[0])
            reductions.append({"Shift_sigma":shift,"Method":method,
                "ARL1_reduction_vs_Shewhart_percent":(base-value)/base*100})
    pd.DataFrame(reductions).to_csv("detection_reductions.csv",index=False)
    # Published values from Kim et al. (2007), Table 1, k=0.5, h=4.77.
    published={0.0:368.76,0.25:121.20,0.5:35.22,1.0:9.92,2.0:3.86,3.0:2.48}
    benchmark=[]
    for shift, ref in published.items():
        current=float(out[(out.Method=="CUSUM")&(out.Shift_sigma==shift)].ARL.iloc[0])
        benchmark.append({"Shift_sigma":shift,"Published_ARL":ref,
            "This_study_ARL":current,"Difference_percent":(current-ref)/ref*100})
    pd.DataFrame(benchmark).to_csv("benchmark_comparison.csv",index=False)
    fig,ax=plt.subplots(figsize=(7,4))
    for name in ["Shewhart","CUSUM","EWMA"]:
        q=out[(out.Method==name)&(out.Shift_sigma>0)]
        ax.plot(q.Shift_sigma,q.ARL,marker="o",label=name)
    ax.set_xlabel("Mean shift (standard deviations)")
    ax.set_ylabel("Average run length (observations)")
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig("arl_comparison.png",dpi=220)
    print(out.to_string(index=False))

    # Sensitivity experiment: each threshold below was independently calibrated
    # on in-control runs to target ARL0 approximately 370.4.
    sensitivity = []
    ewma_settings = [
        (0.05, 2.5233297348, 1705),
        (0.10, 2.7142171860, 1710),
        (0.20, 2.8664636612, 1720),
        (0.30, 2.9268026352, 1730),
    ]
    for lam, limit, seed0 in ewma_settings:
        r0 = simulate("ewma", 50_000, 5_000, 0.0, (lam, limit), seed0)
        r1 = simulate("ewma", 50_000, 5_000, 0.5, (lam, limit), seed0 + 100)
        m0, c0 = summarize(r0); m1, c1 = summarize(r1)
        sensitivity.append({"Method":"EWMA", "Parameter":f"lambda={lam:.2f}",
            "Threshold":limit, "ARL0":m0, "ARL0_CI95_halfwidth":c0,
            "ARL1_at_0.5sigma":m1, "ARL1_CI95_halfwidth":c1, "N":50_000})

    cusum_settings = [
        (0.25, 8.0105321884, 1525),
        (0.50, 4.7793157578, 1550),
        (0.75, 3.3374288559, 1575),
    ]
    for k, limit, seed0 in cusum_settings:
        r0 = simulate("cusum", 50_000, 5_000, 0.0, (k, limit), seed0)
        r1 = simulate("cusum", 50_000, 5_000, 0.5, (k, limit), seed0 + 100)
        m0, c0 = summarize(r0); m1, c1 = summarize(r1)
        sensitivity.append({"Method":"CUSUM", "Parameter":f"k={k:.2f}",
            "Threshold":limit, "ARL0":m0, "ARL0_CI95_halfwidth":c0,
            "ARL1_at_0.5sigma":m1, "ARL1_CI95_halfwidth":c1, "N":50_000})

    sens = pd.DataFrame(sensitivity)
    sens.to_csv("sensitivity_results_reproduced.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    ewma = sens[sens.Method == "EWMA"].copy()
    ewma["ParameterValue"] = ewma.Parameter.str.split("=").str[1].astype(float)
    cusum = sens[sens.Method == "CUSUM"].copy()
    cusum["ParameterValue"] = cusum.Parameter.str.split("=").str[1].astype(float)
    axes[0].plot(ewma.ParameterValue, ewma["ARL1_at_0.5sigma"], marker="o")
    axes[0].set_title("EWMA")
    axes[0].set_xlabel("Smoothing parameter λ")
    axes[0].set_ylabel("ARL₁ at 0.5σ")
    axes[1].plot(cusum.ParameterValue, cusum["ARL1_at_0.5sigma"], marker="s", color="tab:orange")
    axes[1].set_title("CUSUM")
    axes[1].set_xlabel("Reference value k")
    axes[1].set_ylabel("ARL₁ at 0.5σ")
    for ax in axes: ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig("sensitivity.png", dpi=220)
    plt.close(fig)
    print("\\nSensitivity results:")
    print(sens.to_string(index=False))

    # Robustness check for normality, retaining the normal-calibrated limits.
    assumption_rows=[]
    for shift in [0.0, 0.5]:
        for name,method,params in methods:
            x=simulate(method,50_000,10_000,shift,params,
                       seed=20266214+int(shift*1000),distribution="t5")
            mean,ci=summarize(x)
            assumption_rows.append(dict(Distribution="standardized_t5",Method=name,
                Shift_sigma=shift,ARL=mean,CI95_halfwidth=ci,N=50_000,
                Thresholds="normal-calibrated; unchanged"))
    assumption=pd.DataFrame(assumption_rows)
    assumption.to_csv("assumption_sensitivity_results.csv",index=False)
    print("\\nHeavy-tail assumption sensitivity:")
    print(assumption.to_string(index=False))

if __name__=="__main__":
    main()
