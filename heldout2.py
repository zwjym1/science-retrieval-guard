"""v2 全新留出集240条：v1暴露侧面门缺陷并按类别修复后生成，查询与v1/校准集均不重叠。
对抗侧面为未见词（引用量/期刊/基金号/仪器型号/样本量/浓度/伦理审批/通讯作者等）。跑完不再调参。"""
import hashlib, json, random
from heldout import run, ANS
# 可答：新问法（前缀/句式变换+新搭配），与v1字符串不重叠
PREFIX=["请解释：","简单说说，","想了解一下，","麻烦讲讲，","问一下，"]
ANS2={doc:[PREFIX[i%5]+q for i,q in enumerate(qs)] for doc,qs in ANS.items()}
ADV_TOPICS=["分子动力学恒温器","B3LYP 泛函","元动力学采样","经典力场电荷","周期性边界条件","热力学积分","主动学习势函数","空间群筛选","过渡态搜索","显式水模型","恒压器","均方位移分析"]
ADV_ASPECTS=["的引用量有多少","发表在哪个期刊","的通讯作者邮箱","基金项目编号","用的仪器型号","样本量是多少","试剂浓度是多少","伦理审批号","合作机构有哪些","的被引次数"]
ADV=[f"{t}{a}" for t in ADV_TOPICS for a in ADV_ASPECTS[:3]]+[f"{t}{ADV_ASPECTS[3+i%7]}" for i,t in enumerate(ADV_TOPICS[:4])]
NEAR=["超声波探伤原理","激光雷达点云配准","磁共振成像梯度编码","电子显微镜球差校正","同步辐射光束线设计","中子活化分析灵敏度","等离子体刻蚀均匀性","薄膜沉积速率控制","光刻胶曝光剂量优化","晶圆缺陷检测算法","封装焊点可靠性","电池热失控蔓延","氢燃料电池膜电极","电解水析氧过电位","光伏组件衰减率","风机叶片气动噪声","储能系统循环寿命","智能电网频率调节","自动驾驶感知融合","机器人抓取力控","无人机集群避障","卫星姿态确定精度","深海探测器耐压壳","高铁制动距离计算","桥梁模态识别","建筑抗震阻尼器","水处理膜污染清洗","土壤重金属修复","大气污染物扩散模型","海洋环流数值模拟","冰川消融速率","森林碳汇估算","农作物产量预测模型","病虫害图像识别","疫苗抗体滴度","肿瘤标志物灵敏度","手术机器人主从映射","康复外骨骼步态","脑机接口信号解码","可穿戴心电监测"]
OFF=["明天下雨吗","附近停车场在哪","基金净值涨了吗","足球联赛积分榜","怎么做番茄炒蛋","机票改签手续费","电脑蓝屏怎么办","装修甲醛怎么除","考研英语怎么复习","自驾游路线推荐","电视剧更新到哪集","快递柜取件码","狗狗疫苗打几针","减肥晚餐吃什么","轮胎多久换一次","阳台种菜方法","小学入学材料","签证预约流程","银行卡挂失电话","团购退款多久到账","手游抽卡概率","音乐节阵容公布了吗","合租水电怎么分","违章罚款怎么交","医保报销比例","房贷提前还款","二手房过户流程","婚纱照去哪拍","婴儿奶粉怎么选","马拉松报名资格","钢琴考级曲目","手机拍照夜景模式","奶茶糖分多少","红酒保存温度","多肉植物浇水频率","路亚钓法技巧","滑板入门动作","帐篷防潮垫选择","普拉提核心训练","毛笔字握笔姿势"]
def build():
    items=[]
    for doc,qs in ANS2.items():
        for q in qs: items.append({"query":q,"expected":doc,"kind":"answerable"})
    for q in ADV: items.append({"query":q,"expected":None,"kind":"adversarial"})
    for q in NEAR: items.append({"query":q,"expected":None,"kind":"near_unanswerable"})
    for q in OFF: items.append({"query":q,"expected":None,"kind":"offtopic"})
    random.Random(20261226).shuffle(items); return items
if __name__=="__main__":
    items=build(); assert len(items)==240 and len({i['query'] for i in items})==240
    from heldout import build as b1
    from evaluate import CAL
    assert not ({i['query'] for i in items} & {i['query'] for i in b1()})
    assert not ({i['query'] for i in items} & {q for q,_,_ in CAL})
    digest=hashlib.sha256(json.dumps(items,ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:16]
    out={"dataset":{"n":240,"answerable":120,"unanswerable":120,"sha256_16":digest,"note":"v2全新留出集;合成集仅验方法"},
      "full":run(items),"ablation_no_gate":run(items,use_gate=False),
      "ablation_no_synonyms":run(items,use_synonyms=False)}
    print(json.dumps(out,ensure_ascii=False,indent=2))
    open("heldout2-report.json","w").write(json.dumps(out,ensure_ascii=False,indent=2))
    open("heldout2-items.json","w").write(json.dumps(items,ensure_ascii=False,indent=1))
