// Minimal local DOM test of the actual embedded client; no external dependencies.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict')
const raw=fs.readFileSync('index.html','utf8')
const script=raw.split('<script>')[1].split('</script>')[0]
const data=f=>JSON.parse(fs.readFileSync(f,'utf8'))
const catalog=data('catalog.json'),ex=[data('previous.json'),data('axpy_sample.json')]
const elements={},sent=[],headers=[]
class Option{
 constructor(name,v){this.text=name;this.value=v}
}
class Control{
 constructor(){
  this.style={};this.dataset={};this.childNodes=[];this.options=[];this.classList={toggle(){}}
  this.textContent='';this.value='';this.hidden=false;this.disabled=false
 }
 replaceChildren(...v){this.childNodes=v;this.options=v;if(v[0] instanceof Option)this.value=v[0].value}
 append(...v){this.childNodes.push(...v)}
 get lastChild(){return this.childNodes.at(-1)}
 get selectedOptions(){return this.options.filter(x=>x.value===this.value)}
 setAttribute(){}
 querySelector(){return {}}
 showModal(){this.open=true}
 close(){this.open=false}
 scrollIntoView(){}
 insertRow(){const a=new Control;this.append(a);return a}
 insertCell(){return this.insertRow()}
 createTHead(){return this.insertRow()}
 createTBody(){return this.insertRow()}
}
for(const hit of raw.matchAll(/\bid=([\w-]+)/g))elements[hit[1]]=new Control()
const document={createElement:()=>new Control(),getElementById:id=>{if(!elements[id])throw Error('Bad element '+id);return elements[id]}}
const e=elements
e.task.options=Array.from({length:4},()=>({}));e.task.value='run';e.repair.checked=true
const system={busy:false,transfer:true,os:'Linux',wsl:true,cards:[{index:'0',name:'test-gpu',memory:8151,ready:true,cap:'12.0',driver:'621.47'}]}
const plan={details:['首次制包'],issues:[],packages:[],disk:{kind:'wsl',free:937.7*2**30,total:1024*2**30,host:{volume:'D:',available:364*2**30,size:551*2**30},usable:364*2**30}}
const run={document,Option,console,setTimeout,setInterval:()=>{},window:{scrollTo:()=>{}},fetch:async (url,args)=>{
 if(args){sent.push(url);headers.push(args.headers)}
 return{ok:true,json:()=>url.startsWith('/plan/')?plan:({'/state':system,'/examples':ex,'/history':[],'/catalog':catalog,'/probe':null})[url]}
}}
vm.runInNewContext(script,run)
setImmediate(async()=>{
 assert.equal(e.op.value,'softmax')
 assert.equal(e.space.textContent,'364.0 GiB')
 assert.match(e.driveTitle.textContent,/D:/)
 assert.ok(!e.connection.textContent.includes('失败'))
 assert.ok(!e.source.textContent.includes('示例'))
 assert.equal(e.chart.hidden,true)
 assert.equal(e.historyList.childNodes[0].className,'empty')
 assert.equal(e.sampleList.childNodes.length,2)
 assert.match(e.runSource.textContent,/默认分支最新版/)
 assert.ok(!e.src.href.includes('v5.4.0'))
 const liveSample=JSON.parse(JSON.stringify(ex[0]))
 liveSample.env.upstream={library:'FlagGems',commit:'b'.repeat(40)}
 vm.runInNewContext('showRecord(exampleWithCommit,"local")',Object.assign(run,{exampleWithCommit:liveSample}))
 assert.match(e.where.childNodes.at(-1).href,/commit\/b{40}$/)
 vm.runInNewContext('showRecord(exampleWithCommit,"example")',Object.assign(run,{exampleWithCommit:ex[0]}))
 assert.equal(e.go.disabled,false)
 assert.equal(sent.length,0)
 e.bars.childNodes[2].onclick()
 await e.replay.onclick()
 assert.equal(e.shape.value,'2')
 assert.equal(sent.length,0)
 e.config.onsubmit({preventDefault(){}})
 assert.equal(sent.length,0)
 e.confirm.onclick()
 await new Promise(resolve=>setImmediate(resolve))
 assert.deepEqual(sent,['/run/softmax/0/float32/2/repair'])
 e.repoPicker.value='FlagBLAS';e.repoPicker.onchange()
 assert.equal(e.op.value,'axpy')
 const store=new Map()
 run.sessionStorage={getItem:k=>store.get(k),setItem:(k,v)=>store.set(k,v)}
 const rev='a'.repeat(40)
 system.axpy_policy={tasks:['run','prepare'],revision:rev,patch:'test',cap:'12.0'}
 system.cards[0].gpu_key='card1'
 vm.runInNewContext("feed={heads:{FlagBLAS:{commit:'a'.repeat(40)}}};readiness()",run)
 assert.equal(e.patchOpt.value,'')
 assert.equal(e.go.disabled,true)
 e.patchOpt.value='copy';e.patchOpt.onchange()
 const choice=()=>vm.runInNewContext('versionChoice().choice',run)
 e.task.value='prepare'
 assert.equal(choice(),'copy')
 assert.equal(e.patchRow.hidden,false)
 e.task.onchange()
 await new Promise(resolve=>setImmediate(resolve))
 e.config.onsubmit({preventDefault(){}})
 assert.match(e.question.textContent,/兼容副本/)
 e.confirm.onclick()
 await new Promise(resolve=>setImmediate(resolve))
 assert.match(sent.at(-1),/^\/prepare\/axpy\//)
 assert.equal(headers.at(-1)['X-AXPY-Compat'],'1')
 for(const job of ['ab','export']){
   e.task.value=job
   assert.equal(choice(),'original')
   assert.equal(e.patchRow.hidden,true)
 }
 e.task.value='run'
 assert.equal(choice(),'copy')
 system.cards[0].gpu_key='card2';assert.equal(choice(),'')
 system.cards[0].gpu_key='card1';assert.equal(choice(),'copy')
 vm.runInNewContext("feed.heads.FlagBLAS.commit='b'.repeat(40)",run)
 assert.equal(choice(),'original')
 assert.equal(e.patchOpt.disabled,true)
 system.offline_mode=true;assert.equal(choice(),'original');assert.ok(e.patchRow.hidden)
 system.offline_mode=false
 assert.equal(e.chart.hidden,true)
 e.repoPicker.value='FlagGems';e.repoPicker.onchange()
 e.op.value='relu';e.op.onchange()
 assert.equal(e.blank.hidden,false)
 vm.runInNewContext("space({kind:'wsl',free:937.7*2**30,total:1024*2**30,host:null,usable:null})",run)
 assert.equal(e.space.textContent,'未确认')
 assert.ok(!e.space.textContent.includes('937'))
 vm.runInNewContext("progress({task:'run',stage:'prepare',op:'softmax',log:'Successfully installed pip-26.3.1',started:0,now:9,busy:true})",run)
 assert.match(e.advice.textContent,/pip/)
 vm.runInNewContext("progress({task:'run',stage:'error',op:'softmax',log:'error',started:0,now:13,busy:false,failed_stage:'time',message:'失败'})",run)
 assert.equal(e.status.textContent,'失败')
 assert.equal(e.steps.childNodes.at(-1).className,'failed')
 console.log('Disk labels, data provenance, chart, replay, consent, job stages and errors OK')
})
