const assert = require('node:assert/strict');
const test = require('node:test');
const vm = require('node:vm');
const path = require('node:path');
const fs = require('node:fs');
const html = fs.readFileSync(path.join(__dirname, '../ui/web/quill.dc.html'), 'utf8');
const part = html.slice(html.indexOf('  saveSessionSoon(){'), html.indexOf('  // one-click demo:'));

function boot(load) {
  const writes = [];
  const api = {load_session: load, save_session: s => writes.push(s)};
  const window = {pywebview: {api}, quillPiano: {applyState: s => app.take = s, setBehavior: id => app.take.behavior = id || ""}};
  const App = vm.runInNewContext('(class Session {'+part+'})', {window, clearTimeout, setTimeout});
  const app = Object.assign(new App(), {
    take: {notes: []}, collectSession() {return this.take;}, toast() {}
  });
  return {app, writes};
}
test('a slow restoration cannot autosave the blank startup state', async () => {
  let finish;
  const {app,writes} = boot(() => new Promise(resolve => {finish = resolve;}));
  app.saveSessionSoon();
  assert.equal(app._saveT, undefined);
  const pending = app.restoreSession();
  app.saveSessionNow();
  assert.deepEqual(writes, []);
  finish({piano:{notes:[67,71,72]}});
  await pending;
  app.saveSessionNow();
  assert.deepEqual(writes,[{notes:[67,71,72]}]);
  app.take = {notes:[]};
  app.saveSessionNow();
  assert.deepEqual(writes.at(-1),{notes:[]});
});
test('a rejected bridge read keeps the old session safe', async () => {
  const {app,writes} = boot(async () => {throw new Error('unavailable');});
  await app.restoreSession();
  app.saveSessionNow();
  assert.deepEqual(writes, []);
});
test('a first launch with no previous document still allows edits', async () => {
  const {app,writes} = boot(async () => ({}));
  await app.restoreSession();
  app.take = {notes:[64]};
  app.saveSessionNow();
  assert.deepEqual(writes,[{notes:[64]}]);
});
test('the visible timbre wins over an obsolete piano model after restoring', async () => {
  const {app}=boot(async () => ({pair_timbre:'ddsp:Bow92',piano:{notes:[67],neural:'ddsp:Reed63'}}));
  app.pickTimbre = id => {app.take.neural=id;};
  await app.restoreSession();
  assert.equal(app.take.neural,'ddsp:Bow92');
  assert.deepEqual(app.take.notes,[67]);
});

test('trained-key timing is separate from the output device latency', async () => {
  const panel = {hidden: true};
  const output = {parentElement: {}};
  const status = {latency_ms: 6.3, performance: {keys: 0}};
  const window = {pywebview: {api: {get_status: async () => status}}};
  const document = {getElementById: id => ({quillLat: output, quillKeyMeter: panel})[id]};
  let poll;
  const start = html.indexOf('// status bar polling');
  vm.runInNewContext(html.slice(start, html.indexOf('</script>', start)), {
    window, document, setTimeout: fn => { poll = fn; }
  });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(panel.hidden, true);
  status.performance = {keys: 3, sustains_ready: 2, attack_p95_ms: 14, sustain_wait_p95_ms: 170,
                        min_margin_ms: -14, short_loops: 2};
  poll();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(output.textContent, '6.3');
  assert.equal(panel.hidden, false);
  assert.match(panel.textContent, /-14\.0 ms/);
  assert.match(panel.textContent, /session  2/);
  assert.equal(output.parentElement.title, panel.textContent);
  assert.ok(panel.textContent.includes('Sustains ready  2/3'));
  status.performance = {keys: 6, sustains_ready: 0, attack_p95_ms: 18,
                        sustain_wait_p95_ms: null, min_margin_ms: null, short_loops: 60};
  poll();
  await new Promise(resolve => setImmediate(resolve));
  assert.ok(panel.textContent.includes('Sustains ready  0/6'));
  assert.match(panel.textContent, /Min. margin  –/);
  assert.match(panel.textContent, /session  60/);
  status.performance = null;
  poll();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(panel.hidden, true);
  assert.equal(output.parentElement.title, 'Output latency reported by the audio driver');
});

test('Your keys overrides a stale behavior saved in the piano roll', async () => {
  const {app}=boot(async () => ({live_behavior:'', piano:{notes:[64],behavior:'glass'}}));
  await app.restoreSession();
  assert.equal(app.take.behavior,'');
  assert.deepEqual(app.take.notes,[64]);
});

test('bundled recordings show an instrument name and keep their file name as the ID', () => {
  const from = html.indexOf('  toneDisp(name){'), to = html.indexOf('  pairLabel(){');
  const App = vm.runInNewContext('(class {'+html.slice(from, to)+'})', {});
  const app = Object.assign(new App(), { state: {
    tones: [{name:'Bow92',disp:'Bow92'},{name:'Wind92',disp:'Solo horn'},{name:'Reed63'}],
    behaviors: [{name:'violin',builtin:true},{name:'Glass92'},{name:'Reed63'}] } });
  assert.equal(app.timbreDisp('ddsp:Bow92'), 'Violin');
  assert.equal(app.timbreDisp('tone:Bow92'), 'Violin');
  assert.equal(app.timbreDisp('tone:Wind92'), 'Solo horn');   // a name the user chose stays
  assert.equal(app.timbreDisp('tone:Reed63'), 'Reed63');
  assert.equal(app.behDisp('Glass92'), 'Wine Glass');
  assert.equal(app.behDisp('Reed63'), 'Reed63');
  assert.equal(app.behDisp('violin'), 'Violin');
});

test('the status bar reports the output device only while audio is running', async () => {
  const el = { quillLat: {parentElement:{}}, quillAudio: {}, audioDot: {dataset:{}} };
  const status = {latency_ms: 12, audio: {on: true, name: 'Speakers'}};
  let poll;
  const start = html.indexOf('// status bar polling');
  vm.runInNewContext(html.slice(start, html.indexOf('</script>', start)), {
    window: {pywebview: {api: {get_status: async () => status}}},
    document: {getElementById: id => el[id]}, setTimeout: fn => { poll = fn; }
  });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(el.quillAudio.textContent, 'AUDIO · Speakers');
  assert.equal(el.audioDot.dataset.on, true);
  Object.assign(status, {latency_ms: null, audio: {on: false, name: 'Speakers'}});
  poll();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(el.quillAudio.textContent, 'AUDIO · not running');
  assert.equal(el.quillLat.textContent, '–');
});

test('closing waits for the final recording and saves the completed notes', async () => {
  const {app,writes}=boot(async()=>({}));
  await app.restoreSession();
  let finish;
  const pending=new Promise(resolve=>{ finish=resolve; });
  const page={quillPiano:{finishRecording:()=>pending}};
  const close=vm.runInNewContext('(class Close {'+part+'}).prototype.prepareClose',{window:page});
  app.saveSessionNow=async()=>{writes.push(app.take);return true;};
  const closing=close.call(app);
  assert.equal(writes.length,0);
  app.take={notes:[60,64,67]};
  finish();
  assert.equal(await closing,true);
  assert.deepEqual(writes,[app.take]);
});

test('startup pushes the full displayed controls only after the bridge resolves', async () => {
  for (const saved of [{}, {params:{master:.8},adsr:{a:.08,d:.3,s:.7,r:.2}}]) {
    const events=[];
    let finish;
    const api={load_session:async()=>saved,
      set_param:(k,v)=>{events.push([k,v]);},
      set_adsr:(...args)=>{events.push(args);return new Promise(resolve=>{finish=resolve;});},
      desktop_ready:()=>events.push('ready')};
    const window={pywebview:{api},quillPiano:{}};
    const controls=html.slice(html.indexOf('  applyKnob('),html.indexOf('  faderDown(')) +
      html.slice(html.indexOf('  applyAdsr('),html.indexOf('  // SOLO:'));
    const App=vm.runInNewContext('(class {'+part+controls+'})',{window,document:{getElementById:()=>null},clearTimeout,setTimeout});
    const app=Object.assign(new App(),{params:{master:.62,pick:.62},adsrVals:{a:.18,d:.32,s:.55,r:.45},
      refsMap:{},drawAdsr(){},toast(){}});
    const pending=app.restoreSession();
    await new Promise(resolve=>setImmediate(resolve));
    assert.equal(events.includes('ready'),false);
    assert.deepEqual(events,[['master',saved.params?.master??.62],['pick',.62],Object.values(saved.adsr||app.adsrVals)]);
    finish(true);await pending;
    assert.equal(app._sessionReady,true);
    assert.equal(events.at(-1),'ready');
    assert.equal(app._saveT,undefined);
  }
});

test('rapid edits preserve the last value per control even while another write is in flight', async () => {
  const events=[];
  let release;
  const window={pywebview:{api:{
    set_param:(k,v)=>{
      events.push([k,v]);
      if(v===.1) return new Promise(resolve=>{release=resolve;});
    },
    set_output:({monitor})=>events.push(['monitor',monitor])
  }}};
  const code=html.slice(html.indexOf('  applyKnob('),html.indexOf('  faderDown('));
  const App=vm.runInNewContext('(class {'+code+'})',{window});
  const app=new App();
  const first=app.writeControl('noise','set_param','noise',.1);
  await new Promise(resolve=>setImmediate(resolve));
  app.writeControl('noise','set_param','noise',.2);
  const last=app.writeControl('noise','set_param','noise',.9);
  await app.writeControl('output','set_output',{monitor:.25});
  assert.deepEqual(events,[['noise',.1],['monitor',.25]]);
  release();
  await Promise.all([first,last]);
  assert.deepEqual(events,[['noise',.1],['monitor',.25],['noise',.9]]);
  assert.equal(app._writes.size,0);
});

test('protected sessions never save an empty roll and allow cancelling close', async () => {
  const {app,writes} = boot(async () => ({session_error:'Newer session'}));
  const notices = [];
  app.toast = msg => notices.push(msg);
  await app.restoreSession();
  assert.ok(notices.some(msg => msg.includes('Newer session')));
  app.saveSessionSoon();
  await app.saveSessionNow();
  let close = false;
  app.confirmClose = () => close;
  assert.equal(await app.prepareClose(), false);
  close = true;
  assert.equal(await app.prepareClose(), true);
  assert.deepEqual(writes, []);
});
