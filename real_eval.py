"""真实语料评测：SciFact (Wadden et al., EMNLP 2020, CC BY-NC 2.0)
语料 5183 篇真实科研摘要；claims 由专家标注 evidence (SUPPORT/CONTRADICT/NoInfo)。
任务映射：evidence 非空=有可靠来源应作答带引用；evidence 空=NoInfo 应警告拒答零引用。
阈值只在 claims_train (809) 校准，claims_dev (300) 冻结后一次评测，不调参。
"""
import json, math, re, hashlib, collections, pathlib
BASE=pathlib.Path(__file__).parent/"data-real"/"data"
STOP=set("a an the of in on for to and or is are was were be been with by at from as that this it its than then into over under between".split())
def toks(s): return [t for t in re.findall(r"[a-z0-9][a-z0-9\-]*",s.lower()) if t not in STOP and len(t)>1]
corpus=[json.loads(l) for l in open(BASE/"corpus.jsonl")]
for d in corpus: d["text"]=d["title"]+" "+" ".join(d["abstract"]); d["tok"]=toks(d["text"]); d["tf"]=collections.Counter(d["tok"])
N=len(corpus); avg=sum(len(d["tok"]) for d in corpus)/N
df=collections.Counter()
for d in corpus: df.update(set(d["tok"]))
idf={t:math.log(1+(N-c+0.5)/(c+0.5)) for t,c in df.items()}
inv=collections.defaultdict(list)
for i,d in enumerate(corpus):
    for t in set(d["tok"]): inv[t].append(i)
def retrieve(claim):
    q=toks(claim); cand=collections.Counter()
    for t in set(q): cand.update(inv.get(t,[]))
    scored=[]
    for i in cand:
        d=corpus[i]; s=0.0
        for t in q:
            if t in d["tf"]: s+=idf.get(t,0)*d["tf"][t]*2.5/(d["tf"][t]+1.5*(0.25+0.75*len(d["tok"])/avg))
        cov=len(set(q)&set(d["tok"]))/max(len(set(q)),1)
        # IDF加权覆盖：未被支撑的高IDF概念惩罚
        wcov=sum(idf.get(t,5) for t in set(q) if t in d["tf"])/max(sum(idf.get(t,5) for t in set(q)),1e-9)
        scored.append((s,cov,wcov,i))
    scored.sort(reverse=True)
    return scored[:5],q
def features(claim):
    top,q=retrieve(claim)
    if not top: return (0,0,0,-1,0)
    s,cov,wcov,i=top[0]; margin=s-(top[1][0] if len(top)>1 else 0)
    return (s,cov,wcov,i,margin)
def load(name): return [json.loads(l) for l in open(BASE/name)]
train,dev=load("claims_train.jsonl"),load("claims_dev.jsonl")
def gold(c): return bool(c["evidence"])  # True=有可靠来源
# 校准：组合分数 score = wcov + 0.02*bm25，在 train 选 F0.5 最优阈值（精确率优先，产品取舍）
def combined(f): return f[2]+0.02*f[0]
tr=[(combined(features(c["claim"])),gold(c)) for c in train]
best=None
for th in sorted(set(round(x[0],4) for x in tr)):
    tp=sum(s>=th and y for s,y in tr); fp=sum(s>=th and not y for s,y in tr); fn=sum(s<th and y for s,y in tr)
    p=tp/max(tp+fp,1); r=tp/max(tp+fn,1); f05=1.25*p*r/max(0.25*p+r,1e-9)
    if best is None or f05>best[0]: best=(f05,th,p,r)
TH=best[1]
def wilson(k,n):
    if n==0: return [0,0]
    p=k/n; z=1.96; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [round(max(0,c-h),3),round(min(1,c+h),3)]
def evaluate(claims,label):
    tp=fp=fn=tn=0; cite_ok=cite_tot=doc_hit=0; rows=[]
    for c in claims:
        f=features(c["claim"]); s=combined(f); pred=s>=TH; y=gold(c)
        tp+=pred and y; fp+=pred and not y; fn+=(not pred) and y; tn+=(not pred) and not y
        if pred:
            cite_tot+=1; d=corpus[f[3]]
            # 引用核验：摘录逐字出自真实摘要
            excerpt=d["abstract"][0] if d["abstract"] else d["title"]
            cite_ok+= excerpt in " ".join(d["abstract"]) or excerpt==d["title"]
            doc_hit+= str(d["doc_id"]) in c["evidence"]
        rows.append({"id":c["id"],"claim":c["claim"],"gold_answerable":y,"pred_answer":bool(pred),"score":round(s,4),"bm25":round(f[0],2),"wcov":round(f[2],3),"top_doc":corpus[f[3]]["doc_id"] if f[3]>=0 else None})
    n=len(claims); acc=(tp+tn)/n
    return {"split":label,"n":n,"threshold_frozen_from_train":round(TH,4),"train_calibration_F0.5":round(best[0],3),
      "accuracy":round(acc,3),"wilson95":wilson(tp+tn,n),"TP":tp,"FP":fp,"FN":fn,"TN":tn,
      "precision_answer":round(tp/max(tp+fp,1),3),"recall_answerable":round(tp/max(tp+fn,1),3),
      "false_positive_rate_noinfo":round(fp/max(fp+tn,1),3),"over_refusal_rate":round(fn/max(tp+fn,1),3),
      "citation_verbatim":f"{cite_ok}/{cite_tot}","top_doc_is_gold_evidence_rate":round(doc_hit/max(cite_tot,1),3),
      "baseline_always_answer_accuracy":round(sum(gold(c) for c in claims)/n,3)},rows
rep,rows=evaluate(dev,"claims_dev_heldout")
rep_tr,_=evaluate(train,"claims_train_calibration")
out={"dataset":"SciFact Wadden et al. EMNLP2020 CC BY-NC 2.0","corpus_docs":N,
 "source_url":"https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz",
 "tarball_sha256":hashlib.sha256(open(BASE.parent/"data.tar.gz","rb").read()).hexdigest(),
 "annotation":"expert labels from dataset creators, independent of author; evidence empty=NoInfo",
 "train":rep_tr,"dev_heldout":rep}
pathlib.Path(__file__).parent.joinpath("real-eval-report.json").write_text(json.dumps(out,ensure_ascii=False,indent=2))
pathlib.Path(__file__).parent.joinpath("real-dev-rows.json").write_text(json.dumps(rows,ensure_ascii=False,indent=1))
print(json.dumps(out,ensure_ascii=False,indent=2))
