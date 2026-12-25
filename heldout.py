"""留出集评测：阈值/规则冻结后生成，240条平衡集，与24条校准集查询不重叠。
可答120 = 12文档×10种问法(直问/改写/缩写/对比/口语)；不可答120 = 对抗40(主题词重叠+语料没有的侧面)
+ 近域不可答40(科学问题但语料无) + 离题40。盲评：查询打乱、标签单独存放，评分脚本才 join。
合成集仅验方法，非真实文献性能。"""
import hashlib, json, math, random
from retrieval_guard import answer, verify_citation

ANS = {
"SYN-01": ["Berendsen 恒温器是干什么的","Nose-Hoover 方法控制什么量","分子动力学步长通常取多少 fs","模拟里温度靠什么装置维持","恒温器在 MD 中有什么作用","Berendsen 和 Nose-Hoover 都是什么","动力学模拟的步长 1-2 fs 指什么","怎么让模拟体系温度稳定","温度控制常用哪两种恒温器","MD 恒温器选型有哪些"],
"SYN-02": ["B3LYP 为什么比 PBE 贵","交换关联泛函有哪些常用选择","杂化成分指 B3LYP 的什么特点","PBE 是什么类型的泛函","密度泛函里泛函对比看什么","B3LYP 计算成本高的原因","常用泛函 PBE 与 B3LYP 谁含杂化","DFT 泛函怎么选","交换关联项在 DFT 里指什么","B3LYP 和 PBE 成本差在哪"],
"SYN-03": ["元动力学用来估计什么","伞形采样属于什么采样方法","蛋白质折叠自由能面如何获得","增强采样解决什么问题","折叠自由能面采样方法举例","元动力学和伞形采样共同目的","自由能面估计靠什么采样","蛋白质折叠模拟采样难在哪","增强采样方法有哪些","伞形采样与元动力学区别在哪类问题"],
"SYN-04": ["原子电荷怎么拟合","RESP 拟合的是什么量","经典力场包含哪些项","键角二面角属于力场哪部分","非键项描述什么相互作用","力场参数包括电荷吗","电荷分配常用什么方法","二面角项在力场中指什么","经典力场如何描述相互作用","RESP 电荷用于什么"],
"SYN-05": ["PME 处理长程什么作用","截断半径配合什么边界条件","周期性边界条件解决什么","凝聚相模拟静电怎么处理","长程静电用什么方法算","截断半径是什么概念","PME 与截断半径关系","周期性边界为什么需要","静电处理 PME 全称场景","边界条件与截断如何配合"],
"SYN-06": ["热力学积分 TI 估计什么","耦合参数积分算什么差值","FEP 与 TI 共同用途","结合自由能差怎么估计","自由能微扰原理是什么","TI 方法通过什么积分","FEP 估计的是哪种自由能","耦合参数在自由能计算中作用","结合能差计算方法有哪些","微扰法算自由能靠什么"],
"SYN-07": ["机器学习势用什么数据训练","主动学习补采什么构型","DFT 能量与力标注什么","势函数训练构型如何补","高不确定构型怎么处理","机器学习势函数标注来源","主动学习在势函数中作用","构型训练数据包含能量和什么","势函数补数据策略是什么","DFT 标注用于训练什么"],
"SYN-08": ["空间群对称性用于筛选什么","候选晶胞按什么排序","晶体结构预测结合什么筛选","能量排序筛选哪类候选","对称性在晶体预测中作用","晶胞候选如何选出","结构预测筛选依据是什么","空间群与晶胞关系","晶体预测为什么看对称性","候选结构排序看能量吗"],
"SYN-09": ["NEB 方法定位什么","微动弹性带搜索什么路径","过渡态能垒如何找","反应路径搜索用什么方法","NEB 找的是哪种能垒","过渡态搜索方法举例","弹性带方法解决什么问题","反应路径与过渡态关系","能垒定位靠什么算法","NEB 全称场景是什么"],
"SYN-10": ["隐式溶剂用什么近似溶剂化","显式水模型保留什么细节","介电连续介质指什么模型","溶剂化自由能如何近似","氢键细节哪种溶剂模型保留","隐式与显式溶剂取舍","连续介质模型算什么自由能","显式水为什么保留氢键","溶剂模型分哪两类","介电近似用于什么"],
"SYN-11": ["NVT 系综固定什么量","恒压器控制什么量","NPT 与 NVT 区别","压强控制用什么装置","系综固定体积的是哪个","NPT 系综温度压强如何","恒压器在哪个系综用","体积固定温度固定是什么系综","压强靠什么维持稳定","两种系综控制量对比"],
"SYN-12": ["径向分布函数描述什么","MSD 斜率与扩散系数关系","扩散系数从什么斜率估计","RDF 看局域什么结构","均方位移分析轨迹什么量","轨迹分析常用哪两个量","局域结构用什么函数描述","MSD 指什么物理量","扩散快慢怎么从轨迹算","RDF 与 MSD 分别看什么"],
}
# 对抗：主题词与语料重叠，但问的侧面语料没有（售价/剂量等已知侧面只占一部分，含未见侧面）
ADV_TOPICS = ["恒温器","PBE 泛函","伞形采样","RESP 电荷","PME 方法","FEP 方法","机器学习势函数","晶体结构预测","NEB 方法","隐式溶剂模型","NPT 系综","径向分布函数"]
ADV_ASPECTS = ["的作者是谁","是哪一年发表的","的专利号是多少","在哪里能买到","的创始人是谁","相关公司股票代码","的临床疗效如何","的实验误差数值是多少","获过什么奖项","的下载量是多少"]
ADV = [f"{t}{a}" for t in ADV_TOPICS for a in ADV_ASPECTS[:3]] + [f"{t}{ADV_ASPECTS[3+i%7]}" for i,t in enumerate(ADV_TOPICS[:4])]
NEAR = ["量子隧穿效应如何计算","超导临界温度预测方法","光催化水分解机理","锂电池电解液分解路径","酶催化过渡态的同位素效应","石墨烯缺陷形成能","钙钛矿太阳能电池稳定性","核磁共振化学位移预测","红外光谱峰位归属","X 射线衍射峰宽分析","等离子体鞘层厚度","中子散射截面计算","蛋白质二级结构预测准确率","基因编辑脱靶率评估","单细胞测序聚类方法","气候模型云参数化","地震波速层析成像","黑洞吸积盘辐射谱","引力波波形模板匹配","暗物质探测灵敏度","聚变等离子体约束时间","半导体载流子迁移率","拓扑绝缘体表面态","磁性材料居里温度","超快激光脉冲整形","纳米颗粒表面等离激元","燃料电池氧还原活性","二氧化碳电还原选择性","手性分子圆二色谱","荧光寿命成像原理","质谱碎裂模式解析","电化学阻抗谱拟合","流体湍流雷诺应力","多相流界面张力","声学超材料带隙","光纤色散补偿方法","量子点发光效率","有机发光二极管寿命","钙钛矿发光二极管外量子效率","柔性电子弯曲疲劳"]
OFF = ["今天天气怎么样","附近有什么好吃的","股票大盘涨了多少","世界杯决赛谁赢了","怎么做红烧肉","火车票怎么退","手机屏幕碎了怎么办","房贷利率是多少","英语四级怎么备考","周末去哪旅游","电影票房排行榜","快递到哪了","怎么给猫洗澡","健身增肌吃什么","汽车保养周期","装修预算怎么算","幼儿园报名流程","护照办理要多久","信用卡年费多少","外卖优惠券在哪领","游戏新版本更新了什么","演唱会门票怎么抢","租房押金退多少","驾照扣分怎么查","社保缴费基数","公积金贷款额度","二手车估价方法","婚礼场地怎么选","宝宝辅食怎么做","跑步配速怎么提高","吉他入门指法","摄影构图技巧","咖啡豆怎么选","茶叶保存方法","园艺修剪时机","钓鱼饵料配方","滑雪装备清单","露营帐篷推荐","瑜伽动作教程","书法练字方法"]

def build():
    items=[]
    for doc,qs in ANS.items():
        for q in qs: items.append({"query":q,"expected":doc,"kind":"answerable"})
    for q in ADV: items.append({"query":q,"expected":None,"kind":"adversarial"})
    for q in NEAR: items.append({"query":q,"expected":None,"kind":"near_unanswerable"})
    for q in OFF: items.append({"query":q,"expected":None,"kind":"offtopic"})
    random.Random(20261225).shuffle(items)
    return items

def wilson(k,n,z=1.96):
    if n==0: return [0,0]
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [round(max(0,c-h),3),round(min(1,c+h),3)]

def run(items,use_gate=True,use_synonyms=True,use_entailment=True):
    tp=fp=fn=tn=0; cite_ok=cite_n=0; by={}
    for it in items:
        r=answer(it["query"],use_gate=use_gate,use_synonyms=use_synonyms,use_entailment=use_entailment)
        got=r["citations"][0]["id"] if r["citations"] else None
        exp=it["expected"]; ok=(got==exp)
        if exp and got==exp: tp+=1
        elif exp and got is None: fn+=1
        elif exp and got!=exp: fp+=1; fn+=1
        elif not exp and got: fp+=1
        else: tn+=1
        if r["citations"]:
            cite_n+=1; cite_ok+=bool(verify_citation(r["answer"],r["citations"][0])["ok"])
        b=by.setdefault(it["kind"],{"n":0,"correct":0}); b["n"]+=1; b["correct"]+=ok
    n=len(items); correct=tp+tn
    return {"n":n,"accuracy":round(correct/n,3),"accuracy_wilson95":wilson(correct,n),
      "tp":tp,"fp":fp,"fn":fn,"tn":tn,
      "precision_answered":round(tp/max(tp+fp,1),3),"recall_answerable":round(tp/max(tp+fn,1),3),
      "fp_rate_on_negatives":round(fp/max(fp+tn,1),3),
      "citation_verified":f"{cite_ok}/{cite_n}","by_kind":{k:{**v,"acc":round(v['correct']/v['n'],3)} for k,v in sorted(by.items())}}

if __name__=="__main__":
    items=build()
    assert len(items)==240 and len({i['query'] for i in items})==240, len(items)
    # 与校准集不重叠
    from evaluate import CAL
    assert not ({i['query'] for i in items} & {q for q,_,_ in CAL})
    digest=hashlib.sha256(json.dumps(items,ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:16]
    out={"dataset":{"n":240,"answerable":120,"unanswerable":120,"sha256_16":digest,
          "note":"阈值冻结后生成;合成集仅验方法,非真实文献性能"},
      "full":run(items),"ablation_no_gate":run(items,use_gate=False),
      "ablation_no_synonyms":run(items,use_synonyms=False),
      "baseline_always_answer_top1":run(items,use_gate=False,use_synonyms=False)}
    print(json.dumps(out,ensure_ascii=False,indent=2))
    open("heldout-report.json","w").write(json.dumps(out,ensure_ascii=False,indent=2))
    open("heldout-items.json","w").write(json.dumps(items,ensure_ascii=False,indent=1))
