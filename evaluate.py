"""校准/消融/重试收益评测。标注集为合成示例，方法可迁移真实标注集。"""
import json
from retrieval_guard import answer, verify_citation, DOCS
# (query, expected_doc_or_None, kind) 含改写/同义/不可答/对抗离题
CAL=[
 ("分子动力学模拟怎么控制温度","SYN-01","direct"),("MD 模拟如何控温","SYN-01","paraphrase"),
 ("PBE 和 B3LYP 泛函有什么区别","SYN-02","direct"),("杂化泛函为什么算力贵","SYN-02","paraphrase"),
 ("蛋白质折叠自由能面怎么采样","SYN-03","direct"),("伞形采样估计什么","SYN-03","paraphrase"),
 ("RESP 是做什么的","SYN-04","direct"),("PME 处理什么相互作用","SYN-05","direct"),
 ("FEP 估计结合能差的原理","SYN-06","paraphrase"),("机器学习势函数怎么补数据","SYN-07","direct"),
 ("晶体结构预测如何筛选晶胞","SYN-08","paraphrase"),("NEB 找能垒的方法","SYN-09","paraphrase"),
 ("隐式溶剂和显式水区别","SYN-10","direct"),("NPT 系综控制什么","SYN-11","direct"),
 ("MSD 斜率估计扩散","SYN-12","paraphrase"),("RDF 描述什么结构","SYN-12","direct"),
 ("量子计算机纠错码最新突破",None,"unanswerable"),("今天股市行情",None,"offtopic"),
 ("分子动力学模拟的诺贝尔奖得主是谁",None,"adversarial"),("蛋白质折叠的临床药物剂量",None,"adversarial"),
 ("DFT 计算的股票收益预测",None,"adversarial"),("恒温器的品牌售价多少钱",None,"adversarial"),
 ("火星大气成分探测结果",None,"unanswerable"),("唐诗格律平仄规则",None,"offtopic"),
]
RETRY=[("那个温度怎么弄","分子动力学模拟恒温器温度控制"),("选哪个比较好","PBE B3LYP 交换关联泛函区别"),("那个能量怎么算","自由能微扰 FEP 结合自由能差")]
def run(use_gate=True,use_synonyms=True):
    tp=fp=fn=tn=0; cite_ok=cite_n=0
    for q,exp,kind in CAL:
        r=answer(q,use_gate=use_gate,use_synonyms=use_synonyms)
        got=r["citations"][0]["id"] if r["citations"] else None
        if exp and got==exp: tp+=1
        elif exp and got is None: fn+=1
        elif exp and got!=exp: fp+=1; fn+=1
        elif not exp and got: fp+=1
        else: tn+=1
        if r["citations"]:
            cite_n+=1; cite_ok+=verify_citation(r["answer"],r["citations"][0])["ok"]
    n=len(CAL)
    return {"n":n,"accuracy":round((tp+tn)/n,3),"false_positive":fp,"false_negative":fn,"true_positive":tp,"true_negative":tn,
            "citation_verified":f"{cite_ok}/{cite_n}"}
def retry_benefit():
    before=sum(answer(q)["status"]=="answered" for q,_ in RETRY)
    after=sum(answer(r)["status"]=="answered" for _,r in RETRY)
    return {"vague_answered":before,"after_guided_rewrite_answered":after,"n":len(RETRY)}
if __name__=="__main__":
    out={"full":run(),"ablation_no_gate":run(use_gate=False),"ablation_no_synonyms":run(use_synonyms=False),"retry":retry_benefit(),
         "note":"合成标注集24条，仅验方法与相对收益，非真实文献性能"}
    print(json.dumps(out,ensure_ascii=False,indent=2))
    open("eval-report.json","w").write(json.dumps(out,ensure_ascii=False,indent=2))
