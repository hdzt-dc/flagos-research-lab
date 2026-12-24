// Minimal local document harness, no browser or network dependencies.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict')
const raw=fs.readFileSync('index.html','utf8')
const js=raw.split('<script>')[1].split('</script>')[0]
const catalog=JSON.parse(fs.readFileSync('catalog.json','utf8'))
const sample=JSON.parse(fs.readFileSync('previous.json','utf8'))
const elems={},requests=[]
class Element {
 constructor(name,value){this.name=name;this.options=[];this.value=value??name;this.idx=-1;this.cells=[]}
 set selectedIndex(v){this.idx=v;this.val=this.options[v]?.value??''}
 get selectedIndex(){return this.idx}
 set value(v){this.val=String(v??'');this.idx=this.options.findIndex(x=>String(x.value)===this.val)}
 get value(){return this.val}
 replaceChildren(...list){this.options=list;this.selectedIndex=0;this.cells=[]}
 add(x){this.options.push(x)}
 insertRow(){let el=new Element('row');this.cells.push(el);return el}
 insertCell(){let e={};this.cells.push(e);return e}
}
for(let m of raw.matchAll(/\bid=([a-zA-Z0-9_-]+)/g))elems[m[1]]=new Element('')
elems.library.value='FlagGems';elems.standard.checked=true
const document={getElementById:id=>{if(!elems[id])throw Error('Missing control: '+id);return elems[id]},
querySelectorAll:()=>[{href:'https://example.org/one'},{href:'https://example.org/two'}]}
const h={document,Option:Element,setInterval:()=>{},confirm:()=>true,alert:m=>{throw Error(m)},
fetch:async url=>{requests.push(url);return {ok:true,json:()=>({'/catalog':catalog,'/history':[sample],
'/state':{cards:[{name:'test',ready:true,index:'0'}],busy:false,message:'OK',log:''}}[url])}}}
vm.runInNewContext(js,h)
setImmediate(async()=>{
 assert.equal(elems.op.value,'softmax')
 assert.equal(elems.body.cells.length,6)
 assert.equal(elems.ab.disabled,true)
 elems.dtype.value='float32';elems.shape.value='1';elems.dtype.onchange()
 assert.equal(elems.ab.disabled,false)
 elems.repair.checked=true;elems.standard.checked=false;elems.repair.onchange()
 assert.ok(elems.export.hidden)
 await elems.inspect.onclick()
 assert.ok(requests.includes('/inspect/softmax/0/float32/1/repair'))
 await elems.ab.onclick()
 assert.ok(requests.includes('/ab/softmax/0/float32/1/repair'))
 elems.library.value='FlagBLAS';elems.library.onchange()
 assert.equal(elems.op.value,'axpy')
 assert.equal(elems.body.cells.length,0)
 console.log('Dashboard boot, selectors, diagnostics and AB routing OK')
})
