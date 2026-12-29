const test = require('node:test');
const assert = require('node:assert/strict');
const {bindOutputs, position, neutral, shelfDB, units} = require('../ui/web/workspace.js');

test('neutral Studio settings leave the DDSP high shelf and natural release untouched',()=>{
  for(const sr of [44100,48000]){
    for(const f of [0,100,1600,5600,sr/2])assert.equal(shelfDB(neutral.tilt,f,sr),0);
    for(const gain of [0,.25,.7,1]){
      assert.ok(Math.abs(shelfDB(gain,0,sr))<1e-10);
      assert.ok(Math.abs(shelfDB(gain,sr/2,sr)-(gain-.5)*12)<1e-10);
    }
  }
  assert.equal(position('trim',neutral.trim),1);
  assert.equal(units.trim(0),'100% tail');
  assert.equal(units.trim(1),'10% tail');
  assert.equal(units.settle(1),'975 ms');
  assert.equal(units.soften(1),'160 ms');
  assert.equal(units.body(1),'0.0 dB');
});

function rig(){
  const handlers=new Map();
  const app={state:{pairTimbre:'glass'},output:{...neutral}};
  const el={
    closest:()=>el, getAttribute:()=>null, dataset:{},
    firstChild:{getBoundingClientRect:()=>({bottom:200,height:100})},
    addEventListener:(n,f)=>handlers.set(n,f),
    removeEventListener:n=>handlers.delete(n), setPointerCapture:()=>{}
  };
  const unbind=bindOutputs(el,app,(k,v)=>{app.output[k]=v;},()=>assert.fail('unexpected reload'));
  const send=(type,clientY,key)=>handlers.get(type)({type,target:el,button:0,clientY,key,
    preventDefault(){},stopPropagation(){}});
  return {send,el,app,unbind,handlers};
}

test('the original Studio faders drag in gain and retained-tail coordinates',()=>{
  const {send,el,app,unbind,handlers}=rig();
  for (const [f,k] of Object.entries({a:'soften',d:'settle',s:'body',r:'trim'})) {
    el.dataset={fader:f,output:k};
    send('pointerdown',175);
    assert.equal(app.output[k], k==='trim'?.75:.25);
    send('pointermove',125);
    send('pointerup',125);
    assert.equal(app.output[k], k==='trim'?.25:.75);
    send('dblclick',125);
    assert.equal(app.output[k],neutral[k]);
  }
  unbind();
  assert.equal(handlers.size,0);
});

test('late pointer motion cannot write into a newly selected timbre',()=>{
  const {send,el,app}=rig();
  el.dataset={knob:'brightness',output:'tilt'};
  send('pointerdown',150);
  send('pointermove',105);
  assert.equal(app.output.tilt,.75);
  app.state.pairTimbre='tone:Instant';
  send('pointermove',60);send('pointerup',60);
  assert.equal(app.output.tilt,.75);
  delete el.dataset.output;
  send('keydown',0,'Home');
  assert.equal(app.output.tilt,.75);
});

test('DDSP gesture dials adjust the output only and reset independently',()=>{
  const {send,el,app}=rig();
  for (const k of ['depth','rate','slide','pick','air','touch','spread']) {
    el.dataset={output:k};
    send('keydown',0,'PageUp');
    assert.equal(app.output[k],neutral[k]+.1);
    send('keydown',0,'Enter');
    assert.deepEqual(app.output,neutral);
  }
  for (const k of ['rate','depth','slide'])assert.equal(units[k](neutral[k]),'1.00×');
  for (const k of ['pick','air'])assert.equal(units[k](neutral[k]),'0.0 dB');
});
