// node tests/demo_parity.mjs  —— 期望值来自 Python retrieval_guard.answer() 实测
import {createRequire} from 'module';
const {answer} = createRequire(import.meta.url)('../guard.js');
const cases = [
  ['分子动力学模拟怎么控制温度','answered','SYN-01',0.5062],
  ['这篇论文的售价是多少','no_reliable_source','-',0],
  ['量子计算机纠错码最新突破','no_reliable_source','-',0.0229],
  ['PBE和B3LYP有什么区别','answered','SYN-02',0.446],
  ['蛋白质折叠自由能怎么采样','answered','SYN-03',0.6161],
];
let fail=0;
for(const [q,st,id,es] of cases){const r=answer(q);
  const ok=r.status===st&&(r.citations[0]?.id||'-')===id&&Math.abs(r.debug.entail_score-es)<1e-9;
  console.log(ok?'PASS':'FAIL',q,r.status,r.debug.entail_score); if(!ok)fail++;}
process.exit(fail?1:0);
