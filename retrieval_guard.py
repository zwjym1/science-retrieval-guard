"""深势科技 AI产品实习生题目示例：科研检索无可靠来源时的 Agent 行为。

复用 Science Workbench 的检索思路（BM25 式词项匹配 + 来源摘录），
核心规则：没有可靠来源就不编引用，明确警告并引导用户缩小范围重试。
语料为明确标注的合成示例数据，非真实文献。
"""
import math, re
from collections import Counter

# 合成示例语料（标注：非真实文献，仅演示检索与拒答逻辑）
DOCS = [
    {"id": "SYN-01", "title": "合成示例：分子动力学模拟的温度控制方法",
     "text": "分子动力学模拟常用 Berendsen 与 Nose-Hoover 恒温器控制温度，步长通常取 1-2 fs。"},
    {"id": "SYN-02", "title": "合成示例：密度泛函理论交换关联泛函对比",
     "text": "PBE 与 B3LYP 是常用交换关联泛函，B3LYP 含杂化成分，计算成本更高。"},
    {"id": "SYN-03", "title": "合成示例：蛋白质折叠自由能面采样",
     "text": "增强采样方法如伞形采样与元动力学用于估计蛋白质折叠自由能面。"},
    {"id": "SYN-04", "title": "合成示例：力场参数与电荷分配", "text": "经典力场用键角二面角与非键项描述相互作用，原子电荷常用 RESP 拟合。"},
    {"id": "SYN-05", "title": "合成示例：周期性边界与截断半径", "text": "周期性边界条件配合截断半径与 PME 长程静电处理模拟凝聚相体系。"},
    {"id": "SYN-06", "title": "合成示例：自由能微扰与热力学积分", "text": "自由能微扰 FEP 与热力学积分 TI 通过耦合参数积分估计结合自由能差。"},
    {"id": "SYN-07", "title": "合成示例：机器学习势函数训练数据", "text": "机器学习势函数用 DFT 能量与力标注构型训练，主动学习补采高不确定构型。"},
    {"id": "SYN-08", "title": "合成示例：晶体结构预测与对称性", "text": "晶体结构预测结合空间群对称性与能量排序筛选候选晶胞。"},
    {"id": "SYN-09", "title": "合成示例：反应路径与过渡态搜索", "text": "NEB 微动弹性带方法搜索反应路径并定位过渡态能垒。"},
    {"id": "SYN-10", "title": "合成示例：溶剂化与隐式溶剂模型", "text": "隐式溶剂模型用介电连续介质近似溶剂化自由能，显式水模型保留氢键细节。"},
    {"id": "SYN-11", "title": "合成示例：系综与压强控制", "text": "NPT 系综用恒压器控制压强，NVT 系综固定体积与温度。"},
    {"id": "SYN-12", "title": "合成示例：轨迹分析与均方位移", "text": "均方位移 MSD 斜率估计扩散系数，径向分布函数 RDF 描述局域结构。"},
]
# 同义词只收领域专指词；"扩散"等多义通用词不扩展，否则近域问题会被扩展词带进语料（假阳性）
SYNONYMS={"控温":"温度控制 恒温器","恒温":"恒温器 温度","算力贵":"计算成本","结合能":"结合自由能","晶胞":"晶体结构","能垒":"过渡态 反应路径","md":"分子动力学"}
def expand_query(q):
    extra=[v for k,v in SYNONYMS.items() if k in q]
    return q+" "+" ".join(extra)

def tokens(s):
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", s.lower())

def bm25_scores(query, docs=DOCS, k1=1.5, b=0.75):
    qt = tokens(query); N = len(docs)
    doc_tokens = [tokens(d["title"] + d["text"]) for d in docs]
    avg = sum(len(t) for t in doc_tokens) / max(N, 1)
    df = Counter()
    for t in doc_tokens: df.update(set(t))
    scores = []
    for dt in doc_tokens:
        tf = Counter(dt); score = 0.0
        for q in qt:
            if q not in tf: continue
            idf = math.log(1 + (N - df[q] + 0.5) / (df[q] + 0.5))
            score += idf * tf[q] * (k1 + 1) / (tf[q] + k1 * (1 - b + b * len(dt) / avg))
        scores.append(round(score, 3))
    return scores

# 可靠性门槛：最高分低于阈值，或命中词覆盖率过低，判为无可靠来源
SCORE_THRESHOLD = 1.0
# 不支持的提问侧面：语料不含该侧面信息时，即使主题词重叠也拒答（防关键词假阳性）
# 侧面分类法：出处/商业/临床/具体数值/机构等语料未载侧面，问到即拒答（词表按类别扩，不针对单题）
UNSUPPORTED_ASPECTS=["诺贝尔","得主","剂量","临床","售价","多少钱","品牌","股票","收益","行情",
 "作者","创始人","发明人","通讯","哪一年","发表","期刊","引用量","被引","专利","基金","机构","大学排名",
 "买到","购买","价格","报价","工资","招聘","下载量","奖项","获奖","误差数值","样本量","浓度","仪器型号",
 "伦理","审批","疗效","副作用","禁忌","保质期","厂家","供应商","联系方式","电话","地址",
 # 出处/元数据/可复现性侧面（语料为方法内容，不载出处与工件信息）
 "仓库","数据集","复现","许可证","会议","预印本","审稿","致谢","合作者","记录编号","资助","版本号","更新日志","补充材料","图表编号","引用格式","数据可用性","通信地址","orcid"]
STOP=set("是做什么的怎么如何什么为什么区别吗呢的了和与指物理量全称场景共同用途简单说说请解释一下")
COVERAGE_THRESHOLD = 0.34

# --- 向量重排 + 蕴含门（治近域假阳性）---
# 旧门用单字覆盖率，"控制/计算/扩散"等通用词撞字即放行（v2近域假阳6/40）。
# 新门：短语级(2/3-gram)TF-IDF向量余弦重排候选，再用蕴含代理分数判定
# "语料是否真的支撑问题"：余弦 + 二元概念覆盖 + 英文锚词精确命中，
# 且 IDF 加权概念覆盖（未见概念按最高IDF计，未被支撑的概念越重越拒答）。
# 问句填充词先剥离，避免"麻烦讲讲/是什么"稀释概念覆盖。生产环境此层
# 应换真实句向量召回 + NLI蕴含模型，本实现是可复现的本地代理并如实标注。
QUESTION_FILLER=["请解释","简单说说","想了解一下","麻烦讲讲","问一下","是什么","有什么","有哪些","怎么","如何","什么","为什么","靠什么","指什么","吗","呢"]
def _clean(s): return re.sub(r"[^a-z0-9\u4e00-\u9fff]","",s.lower())
def _grams(s):
    s=_clean(s)
    return [s[i:i+n] for n in (2,3) for i in range(len(s)-n+1)]+re.findall(r"[a-z][a-z0-9-]{1,}",s)
_DOC_GRAMS=[Counter(_grams(d["title"]+d["text"])) for d in DOCS]
_DF=Counter()
for _c in _DOC_GRAMS: _DF.update(_c.keys())
_IDF={g:math.log(1+len(DOCS)/(1+_DF[g])) for g in _DF}
_MAX_IDF=math.log(1+len(DOCS))
def _vec(c): return {g:(1+math.log(v))*_IDF.get(g,_MAX_IDF) for g,v in c.items()}
_DOC_VECS=[_vec(c) for c in _DOC_GRAMS]
def entailment(query, idx):
    """蕴含代理：返回 (score, cosine, weighted_concept_coverage, anchor_hits)。"""
    q=query
    for f in QUESTION_FILLER: q=q.replace(f,"")
    qv=_vec(Counter(_grams(q))); dv=_DOC_VECS[idx]
    cos=sum(v*dv.get(g,0) for g,v in qv.items())/((math.sqrt(sum(v*v for v in qv.values()))*math.sqrt(sum(v*v for v in dv.values()))) or 1)
    s=_clean(q); bg={s[i:i+2] for i in range(len(s)-1)}
    dt=_clean(DOCS[idx]["title"]+DOCS[idx]["text"])
    cov=len([g for g in bg if g in dt])/max(len(bg),1)
    wcov=sum(_IDF.get(g,_MAX_IDF) for g in bg if g in dt)/max(sum(_IDF.get(g,_MAX_IDF) for g in bg),1e-9)
    anchors=re.findall(r"[a-z][a-z0-9-]{1,}",q.lower())
    anch=sum(a in dt for a in anchors)
    return round(cos+0.08*cov+0.04*min(anch,2),4), round(cos,4), round(wcov,4), anch
ENTAIL_SCORE_THRESHOLD=0.055
ENTAIL_WCOV_THRESHOLD=0.15
# 焦点蕴含：问题焦点（"X的<焦点>"/"在哪个<焦点>"/"有<焦点>吗"）若含语料未支撑的
# 具体概念，即使主题词全命中也拒答——治未见侧面（主编/版面费/撤稿等）绕过侧面词表。
# 通用问法词（用途/关系/方法等）不是具体概念，剥离后为空则不触发。
GENERIC_FOCUS=["物理量","名称","方法","用途","关系","区别","原理","对象","场景","方式","途径","工具","指标","标准","依据","角色","目标","问题","难点","优势","取舍","构成","归属","位置","类型","维度","设置","差异","思路","作用","列举","举例","对比","共同","哪些","什么","怎么","如何","为什么","是多少","多高","多长","在哪","是谁","吗","的","了","过","有","在","中","与","和","量","差","特点","选项","模型","来源","处理","筛选","应用","搭配","常见","近似","成分","标注","训练数据"]
def focus_unsupported(query, idx):
    if "的" not in query and "在哪个" not in query and not re.search(r"有.+吗",query): return False
    foc=re.split(r"的|在哪个|有(?=.+吗)",query)[-1]
    for g in sorted(GENERIC_FOCUS,key=len,reverse=True): foc=foc.replace(g,"")
    foc=_clean(foc)
    if len(foc)<2: return False
    dt=_clean(DOCS[idx]["title"]+DOCS[idx]["text"])
    bg={foc[i:i+2] for i in range(len(foc)-1)}
    return sum(g in dt for g in bg)/max(len(bg),1) < 0.5

def answer(query, use_gate=True, use_synonyms=True, use_entailment=True):
    original=query
    if use_synonyms: query=expand_query(query)
    scores = bm25_scores(query)
    if use_entailment:
        ents=[entailment(query,i) for i in range(len(DOCS))]  # query已含专指同义词扩展
        best=max(range(len(DOCS)),key=lambda i:ents[i][0])
        e_score,e_cos,e_wcov,e_anch=ents[best]
    else:
        best = max(range(len(DOCS)), key=lambda i: scores[i]) if scores else -1
        e_score,e_cos,e_wcov,e_anch=entailment(query,best) if best>=0 else (0,0,0,0)
    qt = {t for t in tokens(query) if t not in STOP}
    dt = set(tokens(DOCS[best]["title"] + DOCS[best]["text"])) if best >= 0 else set()
    coverage = len(qt & dt) / max(len(qt), 1)
    unsupported=[a for a in UNSUPPORTED_ASPECTS if a in original and a not in DOCS[best]["text"]]
    entail_fail = use_entailment and (e_score < ENTAIL_SCORE_THRESHOLD or e_wcov < ENTAIL_WCOV_THRESHOLD or focus_unsupported(original,best))
    legacy_fail = (not use_entailment) and (scores[best] < SCORE_THRESHOLD or coverage < COVERAGE_THRESHOLD)
    if best < 0 or (use_gate and (unsupported or entail_fail or legacy_fail)):
        return {
            "status": "no_reliable_source",
            "warning": "⚠️ 未找到可靠来源：当前语料中没有能支撑该问题的内容，我不会编造引用或结论。",
            "citations": [],
            "retry_guidance": [
                "缩小范围：加上具体体系/方法名（如恒温器名称、泛函名称）再问",
                "换关键词：用领域标准术语替代口语说法",
                "加约束：指定年份、期刊或材料体系，缩小检索面",
                "或上传你手头的文献，我只基于你提供的来源作答",
            ],
            "debug": {"best_score": scores[best] if best >= 0 else 0, "coverage": round(coverage, 2), "entail_score": e_score, "vector_cosine": e_cos, "weighted_concept_coverage": e_wcov, "anchor_hits": e_anch, "unsupported_aspects": unsupported},
        }
    d = DOCS[best]
    return {
        "status": "answered",
        "answer": d["text"],
        "citations": [{"id": d["id"], "title": d["title"], "excerpt": d["text"], "score": scores[best]}],
        "debug": {"best_score": scores[best], "coverage": round(coverage, 2), "entail_score": e_score, "vector_cosine": e_cos, "weighted_concept_coverage": e_wcov, "anchor_hits": e_anch},
    }

if __name__ == "__main__":
    import json, sys
    for q in sys.argv[1:] or ["分子动力学模拟怎么控制温度", "量子计算机纠错码的最新突破"]:
        print(q); print(json.dumps(answer(q), ensure_ascii=False, indent=2))


def verify_citation(claim, citation):
    """引用核验：摘录必须逐字出自语料且与结论词项重叠达标，防 citation washing。"""
    doc=next((d for d in DOCS if d["id"]==citation.get("id")),None)
    if not doc or citation.get("excerpt") not in doc["text"]: return {"ok":False,"reason":"excerpt_not_verbatim"}
    ct,et=set(tokens(claim)),set(tokens(citation["excerpt"]))
    overlap=len(ct&et)/max(len(ct),1)
    return {"ok":overlap>=0.5,"overlap":round(overlap,3),"reason":"ok" if overlap>=0.5 else "low_overlap"}
