"""v9 头条系统（唯一头条指标集）：词法特征(v2) + 混合检索/NLI 特征(v8) 融合逻辑回归门。

目的：回应评审「precision 0.831(v2) 与 0.791(v8) 两套数字不一致」——
不再并列两套头条，只报一个融合系统的完整指标；v1/v2/v8 降为消融/历史。
模型选择只用 train 809 的 5 折 CV（选 L2 与阈值，F0.5 精确率优先）；
dev 300 只评测一次（dev 在 v1 已看过，非全新留出，如实披露）。
另输出：阈值取舍曲线（产品三档工作点）、错误分析、校准、延迟（词法部分实测）。
特征缓存 rag-v8-features.json 不进仓（由 rag_v8.py 生成）；词法特征现算。
"""
import json, math, pathlib, random, time
ROOT = pathlib.Path(__file__).parent
exec(open(ROOT / "real_eval.py").read().split("train,dev=")[0])
train, dev = load("claims_train.jsonl"), load("claims_dev.jsonl")
def gold(c): return bool(c["evidence"])
def lex_feats(c):
    top, q = retrieve(c["claim"])
    if not top: return [0]*8
    s, cov, wcov, i = top[0]; s2 = top[1][0] if len(top) > 1 else 0
    d = corpus[i]
    best_sent = max((len(set(q) & set(toks(sent))) / max(len(set(q)), 1) for sent in d["abstract"]), default=0)
    return [s/20, cov, wcov, (s-s2)/10, s/max(s2, 1e-9)/3, best_sent, len(q)/15, top[1][2] if len(top) > 1 else 0]
t0 = time.time()
Ltr = [lex_feats(c) for c in train]; Ldv = [lex_feats(c) for c in dev]
lex_ms = (time.time()-t0) / (len(train)+len(dev)) * 1000
cache = json.loads((ROOT/"rag-v8-features.json").read_text())
Xtr = [a + b["feat"] for a, b in zip(Ltr, cache["train"])]
Xdv = [a + b["feat"] for a, b in zip(Ldv, cache["dev"])]
ytr = [int(gold(c)) for c in train]; ydv = [int(gold(c)) for c in dev]
FEAT = ["lex_bm25","lex_cov","lex_wcov","lex_margin","lex_ratio","lex_bestsent","lex_qlen","lex_wcov2",
        "dense1","dense_margin","bm25_1","nli_entail_best","nli_contra_best","nli_neutral_best","nli_entail_2nd","entail_minus_contra"]
def train_lr(X, y, l2=0.01, epochs=400, lr=0.5):
    mu = [sum(r[j] for r in X)/len(X) for j in range(len(X[0]))]
    sd = [math.sqrt(sum((r[j]-mu[j])**2 for r in X)/len(X)) or 1 for j in range(len(X[0]))]
    Z = [[(r[j]-mu[j])/sd[j] for j in range(len(r))] for r in X]
    w = [0.0]*len(X[0]); b = 0.0
    for ep in range(epochs):
        gw = [0.0]*len(w); gb = 0.0
        for z, yi in zip(Z, y):
            p = 1/(1+math.exp(-(sum(a*b_ for a, b_ in zip(w, z))+b))); e = p-yi
            for j in range(len(w)): gw[j] += e*z[j]
            gb += e
        for j in range(len(w)): w[j] -= lr*(gw[j]/len(X)+l2*w[j])
        b -= lr*gb/len(X)
    return w, b, mu, sd
def pred(model, X):
    w, b, mu, sd = model; out = []
    for r in X:
        z = [(r[j]-mu[j])/sd[j] for j in range(len(r))]
        out.append(1/(1+math.exp(-(sum(a*b_ for a, b_ in zip(w, z))+b))))
    return out
def metrics(ps, y, th):
    tp = sum(p >= th and yi for p, yi in zip(ps, y)); fp = sum(p >= th and not yi for p, yi in zip(ps, y))
    fn = sum(p < th and yi for p, yi in zip(ps, y)); tn = sum(p < th and not yi for p, yi in zip(ps, y))
    pr = tp/max(tp+fp, 1); rc = tp/max(tp+fn, 1)
    n = len(y); acc = (tp+tn)/n; z = 1.96; d = 1+z*z/n
    c = (acc+z*z/(2*n))/d; h = z*math.sqrt(acc*(1-acc)/n+z*z/(4*n*n))/d
    return {"acc": round(acc, 3), "wilson95": [round(max(0, c-h), 3), round(min(1, c+h), 3)],
            "precision": round(pr, 3), "recall": round(rc, 3),
            "F0.5": round(1.25*pr*rc/max(0.25*pr+rc, 1e-9), 3), "F1": round(2*pr*rc/max(pr+rc, 1e-9), 3),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "fp_rate_noinfo": round(fp/max(fp+tn, 1), 3), "over_refusal": round(fn/max(tp+fn, 1), 3),
            "coverage_answer_rate": round((tp+fp)/n, 3)}
idx = list(range(len(Xtr))); random.Random(42).shuffle(idx); folds = [idx[i::5] for i in range(5)]
def cv_scores(X, y, l2):
    ps = [0]*len(X)
    for f in folds:
        tr = [i for i in idx if i not in set(f)]
        m = train_lr([X[i] for i in tr], [y[i] for i in tr], l2=l2)
        for i, p in zip(f, pred(m, [X[i] for i in f])): ps[i] = p
    return ps
best = None
for l2 in [0.001, 0.01, 0.1, 1.0]:
    ps = cv_scores(Xtr, ytr, l2)
    for th in [0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7]:
        m = metrics(ps, ytr, th)
        if best is None or m["F0.5"] > best[0]["F0.5"]: best = (m, l2, th, ps)
cv, l2, th, cv_ps = best
model = train_lr(Xtr, ytr, l2=l2)
pdv = pred(model, Xdv)
headline = metrics(pdv, ydv, th)
# 取舍曲线（dev，仅展示产品工作点选择空间，阈值本身由 train CV 定）
curve = [{"threshold": t, **{k: metrics(pdv, ydv, t)[k] for k in ("precision","recall","fp_rate_noinfo","coverage_answer_rate","acc")}}
         for t in [0.3,0.4,0.5,0.6,0.7,0.8]]
# 消融：只词法 / 只 v8 特征（同协议 CV 选参后 dev 评测）
def ablation(cols, name):
    Xa = [[r[j] for j in cols] for r in Xtr]; Xb = [[r[j] for j in cols] for r in Xdv]
    bb = None
    for l2_ in [0.001,0.01,0.1,1.0]:
        ps = cv_scores(Xa, ytr, l2_)
        for th_ in [0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7]:
            m = metrics(ps, ytr, th_)
            if bb is None or m["F0.5"] > bb[0]["F0.5"]: bb = (m, l2_, th_)
    mm = train_lr(Xa, ytr, l2=bb[1])
    return {"name": name, "cv_F0.5": bb[0]["F0.5"], "threshold": bb[2], "dev": metrics(pred(mm, Xb), ydv, bb[2])}
abl = [ablation(list(range(8)), "lexical_only(=v2特征)"), ablation(list(range(8,16)), "hybrid_nli_only(=v8特征)")]
# 校准：dev 分箱（只展示，不调参）
bins = []
for lo in [0,0.2,0.4,0.6,0.8]:
    sel = [(p,y) for p,y in zip(pdv,ydv) if lo <= p < lo+0.2 or (lo==0.8 and p==1.0)]
    bins.append({"bin": f"{lo:.1f}-{lo+0.2:.1f}", "n": len(sel),
                 "mean_score": round(sum(p for p,_ in sel)/len(sel),3) if sel else None,
                 "actual_answerable_rate": round(sum(y for _,y in sel)/len(sel),3) if sel else None})
# 错误分析：FP/FN 各取分数最极端 5 条 + 特征画像
rows = [{"id": c["id"], "claim": c["claim"], "gold": bool(y), "score": round(p,3),
         "pred_answer": p >= th, "tier": "correct_answer" if p >= th else ("ambiguous_retry" if p >= th-0.25 else "incorrect_refuse")}
        for c, p, y in zip(dev, pdv, ydv)]
fps = sorted([r for r in rows if r["pred_answer"] and not r["gold"]], key=lambda r: -r["score"])[:5]
fns = sorted([r for r in rows if not r["pred_answer"] and r["gold"]], key=lambda r: r["score"])[:5]
rep = {"version": "v9 headline: lexical(8)+hybrid/NLI(8) logistic gate, CRAG tiers",
  "dataset": "SciFact EMNLP2020 CC BY-NC 2.0, 5183 abstracts, 1409 expert claims; train809 fit/CV, dev300 eval",
  "feature_names": FEAT, "cv_train": cv, "l2": l2, "threshold_from_train_cv": th,
  "dev_headline": headline, "baseline_always_answer_acc": round(sum(ydv)/len(ydv),3),
  "baseline_always_refuse_acc": round(1-sum(ydv)/len(ydv),3),
  "tradeoff_curve_dev_display_only": curve, "ablations_same_protocol": abl,
  "calibration_bins_dev": bins,
  "latency_lexical_ms_per_claim_measured": round(lex_ms,2),
  "error_examples": {"false_positives_top5": fps, "false_negatives_top5": fns},
  "disclosure": "dev 在 v1 已看过，非全新未污染留出；阈值/正则只由 train CV 定；test 无标签未评；无真实用户"}
(ROOT/"rag-v9-report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2))
(ROOT/"rag-v9-dev-rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
print(json.dumps({k: rep[k] for k in ("cv_train","l2","threshold_from_train_cv","dev_headline","baseline_always_answer_acc","tradeoff_curve_dev_display_only","ablations_same_protocol","calibration_bins_dev","latency_lexical_ms_per_claim_measured")}, ensure_ascii=False, indent=2))
