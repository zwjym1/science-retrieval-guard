// retrieval_guard.py 的浏览器移植：真实计算，非预置场景。任意查询现算 BM25 + 短语 TF-IDF 蕴含门 + 侧面/焦点门。
// 与 Python 版同阈值（entail>=0.055 且 wcov>=0.15）；parity 由 tests/demo_parity.mjs 对照 Python 输出验证。
const DATA = {"DOCS": [{"id": "SYN-01", "title": "合成示例：分子动力学模拟的温度控制方法", "text": "分子动力学模拟常用 Berendsen 与 Nose-Hoover 恒温器控制温度，步长通常取 1-2 fs。"}, {"id": "SYN-02", "title": "合成示例：密度泛函理论交换关联泛函对比", "text": "PBE 与 B3LYP 是常用交换关联泛函，B3LYP 含杂化成分，计算成本更高。"}, {"id": "SYN-03", "title": "合成示例：蛋白质折叠自由能面采样", "text": "增强采样方法如伞形采样与元动力学用于估计蛋白质折叠自由能面。"}, {"id": "SYN-04", "title": "合成示例：力场参数与电荷分配", "text": "经典力场用键角二面角与非键项描述相互作用，原子电荷常用 RESP 拟合。"}, {"id": "SYN-05", "title": "合成示例：周期性边界与截断半径", "text": "周期性边界条件配合截断半径与 PME 长程静电处理模拟凝聚相体系。"}, {"id": "SYN-06", "title": "合成示例：自由能微扰与热力学积分", "text": "自由能微扰 FEP 与热力学积分 TI 通过耦合参数积分估计结合自由能差。"}, {"id": "SYN-07", "title": "合成示例：机器学习势函数训练数据", "text": "机器学习势函数用 DFT 能量与力标注构型训练，主动学习补采高不确定构型。"}, {"id": "SYN-08", "title": "合成示例：晶体结构预测与对称性", "text": "晶体结构预测结合空间群对称性与能量排序筛选候选晶胞。"}, {"id": "SYN-09", "title": "合成示例：反应路径与过渡态搜索", "text": "NEB 微动弹性带方法搜索反应路径并定位过渡态能垒。"}, {"id": "SYN-10", "title": "合成示例：溶剂化与隐式溶剂模型", "text": "隐式溶剂模型用介电连续介质近似溶剂化自由能，显式水模型保留氢键细节。"}, {"id": "SYN-11", "title": "合成示例：系综与压强控制", "text": "NPT 系综用恒压器控制压强，NVT 系综固定体积与温度。"}, {"id": "SYN-12", "title": "合成示例：轨迹分析与均方位移", "text": "均方位移 MSD 斜率估计扩散系数，径向分布函数 RDF 描述局域结构。"}], "SYNONYMS": {"控温": "温度控制 恒温器", "恒温": "恒温器 温度", "算力贵": "计算成本", "结合能": "结合自由能", "晶胞": "晶体结构", "能垒": "过渡态 反应路径", "md": "分子动力学"}, "ASPECTS": ["诺贝尔", "得主", "剂量", "临床", "售价", "多少钱", "品牌", "股票", "收益", "行情", "作者", "创始人", "发明人", "通讯", "哪一年", "发表", "期刊", "引用量", "被引", "专利", "基金", "机构", "大学排名", "买到", "购买", "价格", "报价", "工资", "招聘", "下载量", "奖项", "获奖", "误差数值", "样本量", "浓度", "仪器型号", "伦理", "审批", "疗效", "副作用", "禁忌", "保质期", "厂家", "供应商", "联系方式", "电话", "地址", "仓库", "数据集", "复现", "许可证", "会议", "预印本", "审稿", "致谢", "合作者", "记录编号", "资助", "版本号", "更新日志", "补充材料", "图表编号", "引用格式", "数据可用性", "通信地址", "orcid"], "FILLER": ["请解释", "简单说说", "想了解一下", "麻烦讲讲", "问一下", "是什么", "有什么", "有哪些", "怎么", "如何", "什么", "为什么", "靠什么", "指什么", "吗", "呢"], "GENERIC": ["物理量", "名称", "方法", "用途", "关系", "区别", "原理", "对象", "场景", "方式", "途径", "工具", "指标", "标准", "依据", "角色", "目标", "问题", "难点", "优势", "取舍", "构成", "归属", "位置", "类型", "维度", "设置", "差异", "思路", "作用", "列举", "举例", "对比", "共同", "哪些", "什么", "怎么", "如何", "为什么", "是多少", "多高", "多长", "在哪", "是谁", "吗", "的", "了", "过", "有", "在", "中", "与", "和", "量", "差", "特点", "选项", "模型", "来源", "处理", "筛选", "应用", "搭配", "常见", "近似", "成分", "标注", "训练数据"]};
const DOCS = DATA.DOCS;
function clean(s){return s.toLowerCase().replace(/[^a-z0-9\u4e00-\u9fff]/g,'');}
function tokens(s){return s.toLowerCase().match(/[a-z0-9]+|[\u4e00-\u9fff]/g)||[];}
function grams(s){const c=clean(s);const out=[];for(const n of [2,3])for(let i=0;i+n<=c.length;i++)out.push(c.slice(i,i+n));return out.concat(c.match(/[a-z][a-z0-9-]{1,}/g)||[]);}
function counter(a){const m=new Map();for(const x of a)m.set(x,(m.get(x)||0)+1);return m;}
function expandQuery(q){let extra=[];for(const k in DATA.SYNONYMS)if(q.includes(k))extra.push(DATA.SYNONYMS[k]);return q+' '+extra.join(' ');}
function bm25(query,docs){
  const qt=tokens(query),N=docs.length,dt=docs.map(d=>tokens(d.title+d.text));
  const avg=dt.reduce((a,t)=>a+t.length,0)/Math.max(N,1),df=new Map();
  for(const t of dt)for(const x of new Set(t))df.set(x,(df.get(x)||0)+1);
  return dt.map(t=>{const tf=counter(t);let s=0;for(const q of qt){if(!tf.has(q))continue;
    const idf=Math.log(1+(N-df.get(q)+0.5)/(df.get(q)+0.5));
    s+=idf*tf.get(q)*2.5/(tf.get(q)+1.5*(0.25+0.75*t.length/avg));}return Math.round(s*1000)/1000;});
}
function entailment(query,docs,idx,ctx){
  let q=query;for(const f of DATA.FILLER)q=q.split(f).join('');
  const qv=ctx.vec(counter(grams(q))),dv=ctx.docVecs[idx];
  let dot=0,qn=0,dn=0;for(const [g,v] of qv){qn+=v*v;if(dv.has(g))dot+=v*dv.get(g);}
  for(const v of dv.values())dn+=v*v;
  const cos=dot/((Math.sqrt(qn)*Math.sqrt(dn))||1);
  const s=clean(q),bg=new Set();for(let i=0;i+1<s.length;i++)bg.add(s.slice(i,i+2));
  const dt=clean(docs[idx].title+docs[idx].text);
  let hit=0,wHit=0,wTot=0;
  for(const g of bg){const w=ctx.idf.has(g)?ctx.idf.get(g):ctx.maxIdf;wTot+=w;if(dt.includes(g)){hit++;wHit+=w;}}
  const cov=hit/Math.max(bg.size,1),wcov=wHit/Math.max(wTot,1e-9);
  const anchors=q.toLowerCase().match(/[a-z][a-z0-9-]{1,}/g)||[];
  const anch=anchors.filter(a=>dt.includes(a)).length;
  return {score:Math.round((cos+0.08*cov+0.04*Math.min(anch,2))*10000)/10000,
          cosine:Math.round(cos*10000)/10000,wcov:Math.round(wcov*10000)/10000,anchors:anch};
}
function focusUnsupported(query,docs,idx){
  if(!query.includes('的')&&!query.includes('在哪个')&&!/有.+吗/.test(query))return false;
  let foc=query.split(/的|在哪个|有(?=.+吗)/).pop();
  for(const g of [...DATA.GENERIC].sort((a,b)=>b.length-a.length))foc=foc.split(g).join('');
  foc=clean(foc);if(foc.length<2)return false;
  const dt=clean(docs[idx].title+docs[idx].text),bg=new Set();
  for(let i=0;i+1<foc.length;i++)bg.add(foc.slice(i,i+2));
  let hit=0;for(const g of bg)if(dt.includes(g))hit++;
  return hit/Math.max(bg.size,1)<0.5;
}
function makeCtx(docs){
  const docGrams=docs.map(d=>counter(grams(d.title+d.text))),df=new Map();
  for(const c of docGrams)for(const g of c.keys())df.set(g,(df.get(g)||0)+1);
  const idf=new Map();for(const [g,c] of df)idf.set(g,Math.log(1+docs.length/(1+c)));
  const maxIdf=Math.log(1+docs.length);
  const vec=c=>{const m=new Map();for(const [g,v] of c)m.set(g,(1+Math.log(v))*(idf.has(g)?idf.get(g):maxIdf));return m;};
  return {idf,maxIdf,vec,docVecs:docGrams.map(vec)};
}
function answer(query,docs){
  docs=docs||DOCS;const original=query;query=expandQuery(query);
  const scores=bm25(query,docs),ctx=makeCtx(docs);
  const ents=docs.map((_,i)=>entailment(query,docs,i,ctx));
  let best=0;for(let i=1;i<docs.length;i++)if(ents[i].score>ents[best].score)best=i;
  const e=ents[best];
  const unsupported=DATA.ASPECTS.filter(a=>original.includes(a)&&!docs[best].text.includes(a));
  const entailFail=e.score<0.055||e.wcov<0.15||focusUnsupported(original,docs,best);
  const debug={best_score:scores[best],entail_score:e.score,vector_cosine:e.cosine,
               weighted_concept_coverage:e.wcov,anchor_hits:e.anchors,unsupported_aspects:unsupported,
               ranked:docs.map((d,i)=>({id:d.id,score:scores[i],entail:ents[i].score})).sort((a,b)=>b.entail-a.entail).slice(0,3)};
  if(unsupported.length||entailFail)return {status:'no_reliable_source',
    warning:'⚠️ 未找到可靠来源：当前语料中没有能支撑该问题的内容，我不会编造引用或结论。',citations:[],
    retry_guidance:['缩小范围：加上具体体系/方法名（如恒温器名称、泛函名称）再问','换关键词：用领域标准术语替代口语说法',
      '加约束：指定年份、期刊或材料体系，缩小检索面','或上传你手头的文献，我只基于你提供的来源作答'],debug};
  const d=docs[best];
  return {status:'answered',answer:d.text,
    citations:[{id:d.id,title:d.title,excerpt:d.text,score:scores[best]}],debug};
}
function verifyCitation(claim,citation,docs){
  docs=docs||DOCS;const doc=docs.find(d=>d.id===citation.id);
  if(!doc||!doc.text.includes(citation.excerpt))return {ok:false,reason:'excerpt_not_verbatim'};
  const ct=new Set(tokens(claim)),et=new Set(tokens(citation.excerpt));
  const overlap=[...ct].filter(t=>et.has(t)).length/Math.max(ct.size,1);
  return {ok:overlap>=0.5,overlap:Math.round(overlap*1000)/1000,reason:overlap>=0.5?'ok':'low_overlap'};
}
if(typeof module!=='undefined')module.exports={answer,verifyCitation,DOCS};
