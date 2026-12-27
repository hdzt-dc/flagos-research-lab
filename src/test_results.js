const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict')
const js=fs.readFileSync('index.html','utf8').split('<script>')[1].split('</script>')[0]
new vm.Script(js)
const {validate,signature,match}=vm.runInNewContext(
  js.slice(js.indexOf('function signature'),js.indexOf('function pair'))+
  js.slice(js.indexOf('function validate'),js.indexOf("$('file').onchange"))+
  ';({validate,signature,match})',{catalog:JSON.parse(fs.readFileSync('catalog.json','utf8'))})
const r=JSON.parse(fs.readFileSync('previous.json','utf8'))
validate(r)
const copy=()=>JSON.parse(JSON.stringify(r))
const other=copy()
other.env.gpu='test-device'
assert.equal(signature(other),signature(r))
other.env.seed++
assert.notEqual(signature(other),signature(r))
for(const mutate of [x=>x.rows.pop(),x=>x.rows[0].speedup=10,x=>x.rows[1]=x.rows[0],
  x=>x.rows[1].correct=false,x=>x.rows[2].pytorch_trials_ms=[]]){
  const bad=copy()
  mutate(bad)
  assert.throws(()=>validate(bad))
}
console.log('Historical data, comparison and invalid records OK')

const single=copy()
single.rows=[single.rows[0]]
single.env.selection={dtype:'float32',shape:'0'}
validate(single)
assert.ok(match(single,r))
single.env.selection.shape='1'
assert.throws(()=>validate(single))

validate(JSON.parse(fs.readFileSync('axpy_sample.json','utf8')))
