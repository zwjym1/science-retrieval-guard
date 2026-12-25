"""深势题 v8：参考优秀 RAG 项目重做（真实语料 + 真句向量 + 真 NLI）

设计参考（借鉴范式，非抄代码）：
- CRAG (Yan et al. 2024)：检索质量评估器三档 Correct/Ambiguous/Incorrect
  -> 作答 / 引导改写重试 / 拒答警告。本实现 gate 分数映射三档。
- Self-RAG (Asai et al. 2023)：生成前反思 token 判断是否需要检索、证据是否支撑；
  本实现把反思外化为可测的 NLI 蕴含门（premise=证据句，hypothesis=claim）。
- 混合检索 + RRF 融合（RAGFlow / BGE 系工业范式）：BM25 稀疏 + 句向量稠密，
  Reciprocal Rank Fusion 合并，避免单路召回盲区。
- Cross-encoder 重排（BGE-reranker 范式）：本实现用 NLI cross-encoder
  (nli-MiniLM2-L6-H768) 对 top 文档逐句打蕴含分，兼作重排与门。
- ALCE (Gao et al. 2023) 引用评测：引用必须逐字出自原文且蕴含结论，
  报 citation verbatim 率与金标证据命中率。
- MiniCheck 式 grounding：只判「证据是否支撑 claim」，不判 claim 本身真假。

模型（ONNX 量化，CPU 可复现）：
- 句向量 sentence-transformers/all-MiniLM-L6-v2 (384d, mean pooling)
- NLI cross-encoder/nli-MiniLM2-L6-H768 (contradiction/entailment/neutral)；
  DeBERTa-v3-base 版因本机 CPU 成本作生产替换项，未用于本报告数字

数据：SciFact (Wadden et al. EMNLP 2020, CC BY-NC 2.0)
5183 篇真实摘要，1409 条专家 claim；evidence 非空=有可靠来源，空=NoInfo 应拒答。
阈值/逻辑回归只在 train 809 拟合（5 折 CV 选正则），dev 300 冻结评测。
披露：dev 在 v1/v2 已被看过，非全新未污染留出；test 无标签不评。
"""
import json, math, re, hashlib, collections, pathlib, time
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

BASE = pathlib.Path(__file__).parent
DATA = BASE / "data-real" / "data"
STOP = set("a an the of in on for to and or is are was were be been with by at from as that this it its than then into over under between".split())
def toks(s): return [t for t in re.findall(r"[a-z0-9][a-z0-9\-]*", s.lower()) if t not in STOP and len(t) > 1]

# ---------- 模型 ----------
class Embedder:
    def __init__(self):
        self.tok = Tokenizer.from_file(str(BASE/"models/minilm/tokenizer.json"))
        self.sess = ort.InferenceSession(str(BASE/"models/minilm/model.onnx"), providers=["CPUExecutionProvider"])
    def encode(self, texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            encs = self.tok.encode_batch(texts[i:i+bs])
            L = min(256, max(len(e.ids) for e in encs))
            ids = np.zeros((len(encs), L), dtype=np.int64); mask = np.zeros((len(encs), L), dtype=np.int64)
            for j, e in enumerate(encs):
                ids[j, :min(L,len(e.ids))] = e.ids[:L]; mask[j, :min(L,len(e.ids))] = 1
            tt = np.zeros_like(ids)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in [x.name for x in self.sess.get_inputs()]:
                feeds["token_type_ids"] = tt
            h = self.sess.run(None, feeds)[0]  # (B,L,384)
            m = mask[..., None].astype(np.float32)
            v = (h * m).sum(1) / np.maximum(m.sum(1), 1e-9)
            v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
            out.append(v.astype(np.float32))
        return np.vstack(out)

class NLI:
    """labels: 0 contradiction, 1 entailment, 2 neutral (config.json 核实)"""
    def __init__(self):
        self.tok = Tokenizer.from_file(str(BASE/"models/nli-mini/tokenizer.json"))
        self.sess = ort.InferenceSession(str(BASE/"models/nli-mini/model.onnx"), providers=["CPUExecutionProvider"])
        self.names = [x.name for x in self.sess.get_inputs()]
    def probs(self, pairs, bs=64):
        order = sorted(range(len(pairs)), key=lambda j: len(pairs[j][0])+len(pairs[j][1]))
        pairs = [pairs[j] for j in order]
        out = []
        for i in range(0, len(pairs), bs):
            encs = [self.tok.encode(p, h) for p, h in pairs[i:i+bs]]
            L = min(256, max(len(e.ids) for e in encs))
            ids = np.zeros((len(encs), L), dtype=np.int64)
            mask = np.zeros((len(encs), L), dtype=np.int64)
            for j, e in enumerate(encs):
                n=min(L,len(e.ids)); ids[j, :n] = e.ids[:n]; mask[j, :n] = 1
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.names: feeds["token_type_ids"] = np.zeros_like(ids)
            logits = self.sess.run(None, feeds)[0]
            e = np.exp(logits - logits.max(1, keepdims=True)); out.append(e / e.sum(1, keepdims=True))
        res = np.vstack(out); inv_order = np.argsort(order); return res[inv_order]

# ---------- 语料与 BM25 ----------
corpus = [json.loads(l) for l in open(DATA/"corpus.jsonl")]
for d in corpus:
    d["text"] = d["title"] + ". " + " ".join(d["abstract"])
    d["tok"] = toks(d["text"]); d["tf"] = collections.Counter(d["tok"])
N = len(corpus); avg = sum(len(d["tok"]) for d in corpus)/N
df = collections.Counter()
for d in corpus: df.update(set(d["tok"]))
idf = {t: math.log(1+(N-c+0.5)/(c+0.5)) for t, c in df.items()}
inv = collections.defaultdict(list)
for i, d in enumerate(corpus):
    for t in set(d["tok"]): inv[t].append(i)

# BM25 向量化：posting 数组 numpy 累加（5183 文档全量打分毫秒级）
POST={}
for t,docs in inv.items():
    tf=np.array([corpus[i]["tf"][t] for i in docs],dtype=np.float32)
    dl=np.array([len(corpus[i]["tok"]) for i in docs],dtype=np.float32)
    POST[t]=(np.array(docs), idf.get(t,0)*tf*2.5/(tf+1.5*(0.25+0.75*dl/avg)))
def bm25_scores(claim):
    scores=np.zeros(N,dtype=np.float32)
    for t in toks(claim):
        if t in POST:
            docs,vals=POST[t]; np.add.at(scores,docs,vals)
    return scores
def bm25_top(claim,k=20):
    scores=bm25_scores(claim); idx=np.argsort(-scores)[:k]
    return [(float(scores[i]),int(i)) for i in idx if scores[i]>0]

def load(name): return [json.loads(l) for l in open(DATA/name)]
train, dev = load("claims_train.jsonl"), load("claims_dev.jsonl")
def gold(c): return bool(c["evidence"])

def wilson(k, n):
    if n == 0: return [0, 0]
    p = k/n; z = 1.96; d = 1+z*z/n
    c = (p+z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [round(max(0, c-h), 3), round(min(1, c+h), 3)]

def main():
    t0 = time.time()
    emb, nli = Embedder(), NLI()
    cache = BASE/"models/corpus_emb.npy"
    if cache.exists():
        doc_emb = np.load(cache)
    else:
        doc_emb = emb.encode([d["text"] for d in corpus])
        np.save(cache, doc_emb)
    print(f"corpus emb {doc_emb.shape} {time.time()-t0:.0f}s", flush=True)

    def claim_features(claims):
        """每 claim: 混合检索 RRF top5 -> top3 文档最佳句 NLI -> 特征向量"""
        cemb = emb.encode([c["claim"] for c in claims])
        rows, pairs, pair_idx, sent_jobs = [], [], [], []
        for ci, c in enumerate(claims):
            bm = bm25_top(c["claim"], 20)
            sims = doc_emb @ cemb[ci]
            dn = [(float(sims[i]), i) for i in np.argsort(-sims)[:20]]
            rrf = collections.Counter()
            for rank, (s, i) in enumerate(bm): rrf[i] += 1.0/(60+rank)
            for rank, (s, i) in enumerate(dn): rrf[i] += 1.0/(60+rank)
            top = [i for i, _ in rrf.most_common(5)]
            bm_map = {i: s for s, i in bm}
            rows.append({"top": top, "dense1": float(sims[top[0]]),
                         "dense_margin": float(sims[top[0]]-sims[top[1]]),
                         "bm25_1": bm_map.get(top[0], 0.0),
                         "rrf1": rrf[top[0]]})
            for i in top[:3]:
                sent_jobs.append((ci, i, corpus[i]["abstract"] or [corpus[i]["title"]]))
        # 引用句选择：IDF 加权词项重叠（词法定位，语义判定交 NLI；避免逐句嵌入成本）
        for ci,i,ss in sent_jobs:
            q=set(toks(claims[ci]["claim"]))
            best=max(ss, key=lambda s: sum(idf.get(t,3) for t in q & set(toks(s))))
            pairs.append((best, claims[ci]["claim"])); pair_idx.append((ci,i,best))
        probs = nli.probs(pairs)
        for (ci, i, sent), p in zip(pair_idx, probs):
            r = rows[ci]; r.setdefault("nli", []).append(
                {"doc": i, "sent": sent, "contra": float(p[0]), "entail": float(p[1]), "neutral": float(p[2])})
        for r in rows:
            ns = sorted(r["nli"], key=lambda x: -x["entail"])
            r["best"] = ns[0]
            r["feat"] = [r["dense1"], r["dense_margin"], min(r["bm25_1"], 60)/60,
                         ns[0]["entail"], ns[0]["contra"], ns[0]["neutral"],
                         ns[1]["entail"] if len(ns) > 1 else 0.0,
                         max(x["entail"] for x in ns)-max(x["contra"] for x in ns)]
        print(f"features {len(claims)} {time.time()-t0:.0f}s", flush=True)
        return rows

    cache_f = BASE/"rag-v8-features.json"
    if cache_f.exists():
        _c = json.loads(cache_f.read_text()); tr_rows, dv_rows = _c["train"], _c["dev"]
        print("features from cache", flush=True)
    else:
        tr_rows = claim_features(train); dv_rows = claim_features(dev)
        cache_f.write_text(json.dumps({"train": tr_rows, "dev": dv_rows}, default=lambda o: int(o) if hasattr(o,"item") else str(o)))
    Xtr = np.array([r["feat"] for r in tr_rows]); ytr = np.array([gold(c) for c in train], float)
    Xdv = np.array([r["feat"] for r in dv_rows]); ydv = np.array([gold(c) for c in dev], float)
    mu, sd = Xtr.mean(0), Xtr.std(0)+1e-9
    Ztr, Zdv = (Xtr-mu)/sd, (Xdv-mu)/sd

    def fit_logreg(Z, y, lam):
        w = np.zeros(Z.shape[1]+1); Zb = np.hstack([Z, np.ones((len(Z), 1))])
        for _ in range(300):
            p = 1/(1+np.exp(-Zb@w)); g = Zb.T@(p-y)/len(y) + lam*np.r_[w[:-1], 0]
            w -= 0.5*g
        return w
    def predict(Z, w): return 1/(1+np.exp(-np.hstack([Z, np.ones((len(Z), 1))])@w))
    def f05(p, y, th):
        pred = p >= th; tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
        pr = tp/max(tp+fp, 1); rc = tp/max(tp+fn, 1)
        return 1.25*pr*rc/max(0.25*pr+rc, 1e-9), pr, rc
    # 5 折 CV 选 lam（只用 train）
    rng = np.random.RandomState(42); idx = rng.permutation(len(ytr)); best = None
    for lam in [0.001, 0.01, 0.1, 1.0]:
        scores = []
        for k in range(5):
            te = idx[k::5]; trn = np.setdiff1d(idx, te)
            w = fit_logreg(Ztr[trn], ytr[trn], lam); p = predict(Ztr[te], w)
            scores.append(max(f05(p, ytr[te], th)[0] for th in np.linspace(0.2, 0.9, 71)))
        if best is None or np.mean(scores) > best[0]: best = (float(np.mean(scores)), lam)
    lam = best[1]; w = fit_logreg(Ztr, ytr, lam); ptr = predict(Ztr, w)
    th = max(np.linspace(0.2, 0.9, 141), key=lambda t: f05(ptr, ytr, t)[0])
    pdv = predict(Zdv, w)

    def metrics(p, y, rows, claims, label, th_override=None):
        pred = p >= (th if th_override is None else th_override)
        tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
        cite_ok = cite_tot = doc_hit = 0
        for j, c in enumerate(claims):
            if pred[j]:
                cite_tot += 1; b = rows[j]["best"]; d = corpus[b["doc"]]
                cite_ok += b["sent"] in d["abstract"] or b["sent"] == d["title"]
                doc_hit += str(d["doc_id"]) in c["evidence"]
        n = len(y)
        return {"split": label, "n": n, "accuracy": round((tp+tn)/n, 3), "wilson95": wilson(tp+tn, n),
                "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                "precision_answer": round(tp/max(tp+fp, 1), 3), "recall_answerable": round(tp/max(tp+fn, 1), 3),
                "false_positive_rate_noinfo": round(fp/max(fp+tn, 1), 3),
                "over_refusal_rate": round(fn/max(tp+fn, 1), 3),
                "citation_verbatim": f"{cite_ok}/{cite_tot}",
                "top_doc_is_gold_evidence_rate": round(doc_hit/max(cite_tot, 1), 3),
                "baseline_always_answer_accuracy": round(float(y.mean()), 3)}
    # 消融：去 NLI 特征 / 仅 dense / 仅 BM25 特征子集重训（同协议）
    def ablation(cols, label):
        w2 = fit_logreg(Ztr[:, cols], ytr, lam)
        p2tr = predict(Ztr[:, cols], w2)
        th2 = max(np.linspace(0.2, 0.9, 141), key=lambda t: f05(p2tr, ytr, t)[0])
        return metrics(predict(Zdv[:, cols], w2), ydv, dv_rows, dev, label, th_override=th2)
    feat_names = ["dense1", "dense_margin", "bm25_1", "nli_entail_best", "nli_contra_best",
                  "nli_neutral_best", "nli_entail_2nd", "entail_minus_contra"]
    out = {"version": "v8 hybrid BM25+MiniLM RRF + MiniLM2 NLI gate (CRAG/Self-RAG/ALCE 范式)",
           "dataset": "SciFact EMNLP2020 CC BY-NC 2.0, 5183 abstracts, 1409 expert claims",
           "models": {"embedder": "sentence-transformers/all-MiniLM-L6-v2 ONNX quint8",
                      "nli": "cross-encoder/nli-MiniLM2-L6-H768 ONNX quint8 (DeBERTa-v3-base 版因 CPU 成本保留为生产替换项)"},
           "train_cv_F0.5": round(best[0], 3), "lambda": lam, "threshold_frozen_from_train": round(float(th), 3),
           "feature_names": feat_names, "weights": [round(float(x), 3) for x in w],
           "dev": metrics(pdv, ydv, dv_rows, dev, "claims_dev"),
           "ablation_no_nli": ablation([0, 1, 2], "dev_no_nli"),
           "ablation_dense_only": ablation([0, 1], "dev_dense_only"),
           "ablation_bm25_only": ablation([2], "dev_bm25_only"),
           "disclosure": "dev 在 v1/v2 已看过，非全新留出；test 无标签未评；阈值与模型只用 train 拟合",
           "runtime_sec": round(time.time()-t0)}
    (BASE/"rag-v8-report.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    rows = [{"id": c["id"], "claim": c["claim"], "gold": bool(gold(c)),
             "gate_score": round(float(pdv[j]), 3),
             "tier": "correct_answer" if pdv[j] >= th else ("ambiguous_retry" if pdv[j] >= th-0.25 else "incorrect_refuse"),
             "cite_doc": corpus[dv_rows[j]["best"]["doc"]]["doc_id"],
             "cite_sent": dv_rows[j]["best"]["sent"],
             "entail": round(dv_rows[j]["best"]["entail"], 3)} for j, c in enumerate(dev)]
    (BASE/"rag-v8-dev-rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
