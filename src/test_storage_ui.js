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
e.task.options=Array.from({length:4},()=>({}));e.task.value='run';e.repair.checked=true
const system={busy:false,transfer:true,os:'Linux',wsl:true,cards:[{index:'0',name:'test-gpu',memory:8151,ready:true,cap:'12.0',driver:'621.47'}]}
const plan={details:['首次制包'],issues:[],packages:[],disk:{kind:'wsl',free:937.7*2**30,total:1024*2**30,host:{volume:'D:',available:364*2**30,size:551*2**30},usable:364*2**30}}
const run={document,Option,console,setTimeout,setInterval:()=>{},window:{scrollTo:()=>{}},fetch:async (url,args)=>{
 if(args)sent.push(url)
 return{ok:true,json:()=>url.startsWith('/plan/')?plan:({'/state':system,'/examples':ex,'/history':[],'/catalog':catalog,'/probe':null})[url]}
}}

Control.prototype.append=function(...v){this.childNodes.push(...v)}
Control.prototype.showModal=function(){this.open=true}
Control.prototype.close=function(){this.open=false}
Control.prototype.replaceChildren=function(...v){this.childNodes=v}
const oldFetch=run.fetch,calls=[]
const dataSet={default:'/home/lab/.flagos-lab',root:'/home/lab/.flagos-lab',custom:false,origin:'/usr/bin/python3',disk:plan.disk,parent:'',items:[
 {kind:'root',id:'root',exists:true,explorer:'Explorer path',path:'/home/lab/.flagos-lab'},
 {kind:'env',id:'repair:key',key:'key',title:'FlagGems',live:true,exists:true,size:1024,path:'/root/repair/key',venv:'/root/repair/key/env'},
 {kind:'cache',id:'pip',title:'pip',size:216,exists:true,path:'cache/pip'},
 {kind:'protected',title:'history',size:33,exists:true,path:'runs',blocked:'protected'}]}
plan.key='key';plan.install_path=dataSet.items[1].venv
run.window.scrollTo=()=>{}
run.fetch=async(url,opts)=>{
 if(url!=='/api/v1/storage')return oldFetch(url,opts)
 if(!opts)return{ok:true,json:()=>dataSet}
 const data=JSON.parse(opts.body)
 calls.push(data)
 return {ok:true,json:()=>({preview:{item:dataSet.items[1],token:'abc'},packages:{packages:[{name:'torch',source:'original',version:'x',path:'/home/test'}]},confirm:{removed:true},open:{opened:true},location:{root:'/new'}}[data.action])}
}
const create=document.createElement
document.createElement=()=>{const n=create();n.childNodes=[];n.style={setProperty(){}};n.classList={add(){},toggle(){}};return n}
const tick=()=>new Promise(resolve=>setImmediate(resolve))
vm.runInNewContext(script,run)
setImmediate(async()=>{
 await tick()
 assert.equal(e.location.textContent.includes(plan.install_path),true)
 e.storageJump.onclick()
 await tick()
 assert.equal(e.storageLab.hidden,false)
 assert.equal(e.desk.hidden,true)
 assert.equal(e.envRows.childNodes.length,1)
 assert.equal(e.storeStats.childNodes.length,4)
 assert.equal(e.storePath.textContent,'Explorer path')
 assert.equal(e.storeBar.childNodes.length,3)
 assert.equal(e.storeMsg.textContent,'')
 const row=e.envRows.childNodes[0]
 const expand=row.childNodes.at(-1)
 expand.open=true;expand.ontoggle();await tick()
 assert.equal(calls.at(-1).action,'packages')
 assert.equal(expand.childNodes[1].childNodes.length,2)
 const buttons=row.childNodes[0].childNodes.at(-1).childNodes
 await buttons[0].onclick();assert.equal(calls.at(-1).action,'open')
 await buttons[1].onclick()
 assert.equal(calls.at(-1).action,'preview')
 assert.ok(e.storeDialog.open)
 e.storeCancel.onclick()
 assert.equal(calls.filter(x=>x.action==='confirm').length,0)
 await buttons[1].onclick()
 e.storeConfirm.onclick()
 await tick()
 assert.deepEqual(calls.at(-1),{action:'confirm',token:'abc'})
 e.editRoot.onclick();e.storeInput.value='~/Experiments';e.applyRoot.onclick()
 assert.notEqual(calls.at(-1).action,'location')
 e.storeConfirm.onclick()
 await tick()
 assert.deepEqual(calls.at(-1),{action:'location',parent:'~/Experiments'})
 e.deskTab.onclick()
 assert.equal(e.storageLab.hidden,true)
 assert.ok(!e.modal.open)
 console.log('Storage page, rows, dependency table, open, cancel, confirmation and profile switch OK')
})
