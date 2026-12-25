"""v2: 特征+逻辑回归，模型选择只用 train 5折CV，dev冻结评测。已披露 dev 首跑0.700 被看过。"""
import json,math,pathlib,random
exec(open(pathlib.Path(__file__).parent/"real_eval.py").read().split("train,dev=")[0])
train,dev=load("claims_train.jsonl"),load("claims_dev.jsonl")
def gold(c): return bool(c["evidence"])
def feats(c):
    top,q=retrieve(c["claim"])
    if not top: return [0]*8
    s,cov,wcov,i=top[0]; s2=top[1][0] if len(top)>1 else 0
    d=corpus[i]
    # 最佳句覆盖
    best_sent=max((len(set(q)&set(toks(sent)))/max(len(set(q)),1) for sent in d["abstract"]),default=0)
    return [s/20,cov,wcov,(s-s2)/10,s/max(s2,1e-9)/3,best_sent,len(q)/15,top[1][2] if len(top)>1 else 0]
Xtr=[feats(c) for c in train]; ytr=[int(gold(c)) for c in train]
Xdv=[feats(c) for c in dev]; ydv=[int(gold(c)) for c in dev]
def train_lr(X,y,l2=0.01,epochs=300,lr=0.5):
    mu=[sum(r[j] for r in X)/len(X) for j in range(len(X[0]))]
    sd=[math.sqrt(sum((r[j]-mu[j])**2 for r in X)/len(X)) or 1 for j in range(len(X[0]))]
    Z=[[(r[j]-mu[j])/sd[j] for j in range(len(r))] for r in X]
    w=[0.0]*len(X[0]); b=0.0
    for ep in range(epochs):
        gw=[0.0]*len(w); gb=0.0
        for z,yi in zip(Z,y):
            p=1/(1+math.exp(-(sum(a*b_ for a,b_ in zip(w,z))+b))); e=p-yi
            for j in range(len(w)): gw[j]+=e*z[j]
            gb+=e
        for j in range(len(w)): w[j]-=lr*(gw[j]/len(X)+l2*w[j])
        b-=lr*gb/len(X)
    return w,b,mu,sd
def pred(model,X):
    w,b,mu,sd=model; out=[]
    for r in X:
        z=[(r[j]-mu[j])/sd[j] for j in range(len(r))]
        out.append(1/(1+math.exp(-(sum(a*b_ for a,b_ in zip(w,z))+b))))
    return out
def metrics(ps,y,th=0.5):
    tp=sum(p>=th and yi for p,yi in zip(ps,y)); fp=sum(p>=th and not yi for p,yi in zip(ps,y))
    fn=sum(p<th and yi for p,yi in zip(ps,y)); tn=sum(p<th and not yi for p,yi in zip(ps,y))
    pr=tp/max(tp+fp,1); rc=tp/max(tp+fn,1)
    return {"acc":round((tp+tn)/len(y),3),"precision":round(pr,3),"recall":round(rc,3),
      "F0.5":round(1.25*pr*rc/max(0.25*pr+rc,1e-9),3),"TP":tp,"FP":fp,"FN":fn,"TN":tn,
      "fp_rate":round(fp/max(fp+tn,1),3),"over_refusal":round(fn/max(tp+fn,1),3)}
# train 5折CV选 l2 和阈值
idx=list(range(len(Xtr))); random.Random(42).shuffle(idx); folds=[idx[i::5] for i in range(5)]
best=None
for l2 in [0.001,0.01,0.1,1.0]:
    ps=[0]*len(Xtr)
    for f in folds:
        tr=[i for i in idx if i not in set(f)]
        m=train_lr([Xtr[i] for i in tr],[ytr[i] for i in tr],l2=l2)
        for i,p in zip(f,pred(m,[Xtr[i] for i in f])): ps[i]=p
    for th in [0.4,0.45,0.5,0.55,0.6,0.65]:
        m=metrics(ps,ytr,th)
        if best is None or m["F0.5"]>best[0]["F0.5"]: best=(m,l2,th)
cv,l2,th=best
model=train_lr(Xtr,ytr,l2=l2)
rep={"method":"BM25+覆盖+句覆盖特征逻辑回归","cv_train":cv,"l2":l2,"threshold_from_cv":th,
 "dev":metrics(pred(model,Xdv),ydv,th),"dev_baseline_always_answer":round(sum(ydv)/len(ydv),3),
 "note":"dev首跑v1 0.700已看过，v2模型选择只用train CV，dev非全新未污染，如实披露"}
print(json.dumps(rep,ensure_ascii=False,indent=2))
pathlib.Path(__file__).parent.joinpath("real-eval-v2-report.json").write_text(json.dumps(rep,ensure_ascii=False,indent=2))
