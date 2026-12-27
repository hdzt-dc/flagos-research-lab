// Minimal local DOM test of the actual embedded client; no external dependencies.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict')
const raw=fs.readFileSync('index.html','utf8')
const script=raw.split('<script>')[1].split('</script>')[0]
const data=f=>JSON.parse(fs.readFileSync(f,'utf8'))
const catalog=data('catalog.json'),ex=[data('previous.json'),data('axpy_sample.json')]
const elements={},sent=[]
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
const overview={repos:[{name:'FlagGems',ref:'v5.4.0',about:'通用算子',count:3},{name:'FlagNewLab',about:'科学计算',count:1,ref:'d'.repeat(40)}],total:2,scanned:2,events:[],errors:{},pins:[],auto:true}
catalog.abs={...catalog.softmax,name:'abs',dtypes:['float32'],adapter:'unary',verified:false}
const rows={FlagGems:[{key:'mm',local:'mm'},{key:'candidate',test:'tests/test_candidate.py'},{key:'abs',local:'abs'}],FlagNewLab:[{key:'mm',test:'tests/test_mm.py'}]}
for(const c of Object.values(e)) c.focus=()=>{}

e.task.options=Array.from({length:4},()=>({}));e.task.value='run';e.repair.checked=true
const system={busy:false,transfer:true,os:'Windows',wsl:true,cards:[{index:'0',name:'test-gpu',memory:8151,ready:true,cap:'12.0',driver:'621.47'}]}
const plan={details:['首次制包'],issues:[],packages:[],disk:{kind:'wsl',free:937.7*2**30,total:1024*2**30,host:{volume:'D:',available:364*2**30,size:551*2**30},usable:364*2**30}}
const run={document,Option,console,setTimeout,setInterval:()=>{},window:{scrollTo:()=>{}},fetch:async (url,args)=>{
 if(args)sent.push(url)
 if(url==='/ubuntu')return{ok:true,json:()=>({ok:true})}
 if(url==='/registry')return{ok:true,json:()=>overview}
 if(url.startsWith('/registry/')){const name=url.split('/')[2];return{ok:true,json:()=>({name,rows:rows[name],examples:['examples/solver.py'],ref:'a'.repeat(40)})}}

 return{ok:true,json:()=>url.startsWith('/plan/')?plan:({'/state':system,'/examples':ex,'/history':[],'/catalog':catalog,'/probe':null})[url]}
}}

vm.runInNewContext(script,run)
const ev=s=>vm.runInNewContext(s,run)
setImmediate(async()=>{
 await ev('refreshIndex()')
 assert.equal(ev('feed.total'),2)
 assert.deepEqual(Array.from(e.repoPicker.options,v=>v.value).sort(),['FlagBLAS','FlagGems'])
 e.repoPicker.value='FlagNewLab'
 e.repoPicker.onchange()
 assert.notEqual(e.repoPicker.value,'FlagNewLab')
 assert.equal(e.browseSelected.hidden,true)
 e.repoPicker.value='FlagGems'
 e.repoPicker.onchange()
 assert.equal(e.runConfig.hidden,false)

 assert.ok(!sent.includes('/ubuntu'))
 assert.equal(typeof e.openUbuntu.onclick,'function')
 assert.equal(e.winEntry.hidden,false)
 run.confirm=()=>false
 await e.openUbuntu.onclick()
 assert.ok(!sent.includes('/ubuntu'))
 run.confirm=()=>true
 await e.openUbuntu.onclick()
 assert.equal(sent.pop(),'/ubuntu')
 ev("host.os='Linux'")
 assert.match(ev("repoState({name:'FlagGems',when:1700000000,count:2,ref:'aaa'})"),/2 项/)
 assert.match(ev("repoState({name:'FlagNewLab',stale:true})"),/变化/)
 ev("feed.busy=true;feed.queue=['FlagNewLab'];feed.progress=[]")
 assert.match(ev("repoState({name:'FlagNewLab'})"),/检查中/)
 ev("feed.busy=false;feed.queue=[]")

 e.registryTab.onclick()
 await new Promise(r=>setImmediate(r))
 assert.equal(e.examplePaths.childNodes.length,1)
 assert.match(e.exampleCount.textContent,/1 条/)
 e.exampleQuery.value='not_here';e.exampleQuery.oninput()
 assert.match(e.exampleCount.textContent,/0 条/)
 e.regFilter.value='todo';e.regFilter.onchange()
 assert.match(e.shownCount.textContent,/匹配 1 /)
 e.regFilter.value='run';e.opQuery.value='abs';e.opQuery.oninput()
 assert.match(e.shownCount.textContent,/匹配 1 /)
 assert.equal(ev("mergedRows('FlagNewLab',[{key:'mm',local:'mm'}])[0].local"),null)
 assert.equal(e.opRows.childNodes.length,1)
 ev("jumpOp('abs')")
 assert.equal(e.op.value,'abs')
 assert.equal(e.desk.hidden,false)
 assert.deepEqual(sent,[])
 assert.ok(!raw.includes('每 12 小时检查'))
 assert.ok(!raw.includes('autoSync'))
 assert.ok(!script.includes('setInterval(()=>{if(!watchUpdate)refreshIndex()'))
 overview.errors={FlagGems:'GitHub HTTP 503 · 服务暂不可用',FlagNewLab:'连接超时'}
 await ev('refreshIndex()')
 assert.equal(e.syncIssues.hidden,false)
 assert.match(e.issueCount.textContent,/2 项/)
 assert.match(e.issueList.childNodes[0].childNodes[1].textContent,/503/)
 assert.ok(!raw.includes('id=syncNow')&&!raw.includes('id=focusSync'))
 overview.errors=Object.fromEntries(Array.from({length:7},(_,i)=>['FlagOld'+i,'上游响应异常，未覆盖旧记录']))
 overview.check={started:1234,scope:'all',saved:false,checked:[]}
 overview.error='第 2 页：传输不完整'
 await ev('refreshIndex()')
 assert.match(e.syncTitle.textContent,/本地目录/)
 assert.match(e.issueCount.textContent,/7 项历史待复查/)
 assert.match(e.issueList.childNodes[0].childNodes[1].textContent,/本次未复查/)
 assert.match(e.syncError.textContent,/本地目录/)
 overview.check={}
 overview.error=''
 overview.errors={}
 await ev('refreshIndex()')
 assert.equal(e.syncIssues.hidden,true)
 assert.deepEqual(sent,[])
 e.savedTab.onclick()
 assert.equal(e.registry.hidden,true)
 console.log('Discovery list, candidate filter, search, isolation and navigation OK')
})
