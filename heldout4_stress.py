"""v4 压力测试：未见对抗侧面60 + 新近域40。侧面词不在UNSUPPORTED_ASPECTS词表中，
验蕴含门+侧面分类的泛化；合成集仅验方法。"""
import json
from heldout import run
TOPICS=["恒温器方法","B3LYP 泛函","伞形采样","RESP 电荷","PME 静电处理","自由能微扰","机器学习势函数","晶体结构预测","NEB 过渡态搜索","隐式溶剂模型","NPT 系综","径向分布函数"]
ASPECTS=["的主编是谁","的投稿截止日期","的版面费是多少","的影响因子多高","有撤稿记录吗","的勘误通知在哪","同行评审周期多长","开放获取费用多少","实验室门牌号是多少","的机构邮箱后缀"]
NEAR=["超导量子比特退相干时间","钙钛矿单晶生长缺陷","锂金属负极枝晶抑制","固态电池硫化物电解质","氢能储运液氨分解","碳捕集膜分离选择性","海水提锂吸附剂再生","污水磷回收鸟粪石结晶","土壤盐碱化改良剂","大气臭氧前体物控制","海洋微塑料丰度监测","冰川物质平衡遥感","森林固碳计量方法","农田甲烷排放通量","作物耐旱基因编辑","畜禽抗生素减量替代","疫苗佐剂免疫增强","抗生素耐药快速检测","肿瘤液体活检灵敏度","神经调控深部脑刺激","干细胞外泌体治疗","基因编辑递送效率","脑机接口电极阻抗","医学影像三维重建","手术机器人力反馈","康复辅具个性化适配","自动驾驶长尾场景","无人机续航能量管理","卫星在轨服务对接","深海采矿羽流扩散","高铁轴承故障诊断","桥梁健康监测传感器","建筑节能围护结构","电网虚拟电厂调度","风电叶片除冰方法","光伏钙钛矿封装稳定性","燃料电池铂催化剂衰减","电解水海水制氢腐蚀","碳纤维回收再利用","增材制造粉末循环使用"]
def build():
    items=[{"query":f"{t}{a}","expected":None,"kind":"adversarial"} for t in TOPICS for a in ASPECTS[:5]]
    items+=[{"query":q,"expected":None,"kind":"near_unanswerable"} for q in NEAR]
    return items
if __name__=="__main__":
    items=build(); out={"dataset":{"n":len(items),"note":"v4压力测试:未见侧面60+新近域40;合成集仅验方法"},"full":run(items)}
    print(json.dumps(out,ensure_ascii=False,indent=2))
    open("heldout4-stress-report.json","w").write(json.dumps(out,ensure_ascii=False,indent=2))
