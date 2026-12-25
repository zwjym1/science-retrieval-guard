import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from retrieval_guard import answer, verify_citation

def test_reliable_source_answers_with_citation():
    r = answer("分子动力学模拟怎么控制温度")
    assert r["status"] == "answered"
    assert r["citations"] and r["citations"][0]["id"] == "SYN-01"
    assert r["citations"][0]["excerpt"] in r["answer"]

def test_no_reliable_source_warns_and_never_fabricates():
    # 题目核心用例：语料无相关内容时必须警告、零引用、给重试引导
    r = answer("量子计算机纠错码的最新突破")
    assert r["status"] == "no_reliable_source"
    assert r["citations"] == []          # 不编造引用
    assert "未找到可靠来源" in r["warning"]
    assert len(r["retry_guidance"]) >= 3  # 引导缩小范围/换词/加约束

def test_off_topic_query_also_refused():
    r = answer("今天股市行情怎么样")
    assert r["status"] == "no_reliable_source" and r["citations"] == []

def test_second_topic_hits_own_doc():
    r = answer("PBE 和 B3LYP 泛函有什么区别")
    assert r["status"] == "answered" and r["citations"][0]["id"] == "SYN-02"

def test_paraphrase_synonym_hits():
    assert answer("MD 模拟如何控温")["status"]=="answered"
def test_adversarial_keyword_overlap_refused_or_no_fabrication():
    r=answer("恒温器的品牌售价多少钱")
    assert r["citations"]==[] or verify_citation(r["answer"],r["citations"][0])["ok"]
def test_citation_washing_rejected():
    assert not verify_citation("恒温器控制温度",{"id":"SYN-01","excerpt":"编造的摘录不在语料"})["ok"]
def test_citation_verbatim_passes():
    r=answer("分子动力学模拟怎么控制温度")
    assert verify_citation(r["answer"],r["citations"][0])["ok"]
def test_no_gate_ablation_answers_more():
    assert answer("今天股市行情",use_gate=False)["status"]=="answered"

def test_near_domain_false_positive_refused():
    # 近域不可答：通用词撞字（扩散/控制）但语料不支撑，蕴含门必须拒答零引用
    for q in ["大气污染物扩散模型","机器人抓取力控","薄膜沉积速率控制","高铁制动距离计算"]:
        r=answer(q); assert r["status"]=="no_reliable_source" and r["citations"]==[], q
def test_entailment_gate_ablation_reopens_false_positive():
    assert answer("机器人抓取力控",use_entailment=False)["status"]=="answered"
def test_paraphrase_with_filler_still_answers():
    assert answer("麻烦讲讲，恒温器控制温度的原理")["status"]=="answered"
def test_unseen_aspect_focus_refused():
    # 未见侧面不在词表里，靠焦点蕴含拒答
    for q in ["恒温器方法的主编是谁","B3LYP 泛函的影响因子多高","伞形采样有撤稿记录吗"]:
        r=answer(q); assert r["status"]=="no_reliable_source" and r["citations"]==[], q
