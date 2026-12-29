const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

function loadRoll(script, api, hooks = {}, controls = {}, timer = null) {
  const noop = () => {};
  const context = new Proxy({}, { get: (_, key) =>
    key === 'createLinearGradient' ? () => ({ addColorStop: noop }) : noop });
  const canvas = {
    getContext: () => context,
    getBoundingClientRect: () => ({ width: 600, height: 200 }),
    addEventListener: noop,
  };
  const window = { addEventListener: noop, pywebview: { api }, quillWebApi: api, ...hooks };
  let init;
  const globals = { window, performance, document: { getElementById: id => id === 'prCanvas' ? canvas : controls[id] || null },
    setInterval: fn => { init = fn; }, clearInterval: noop, setTimeout: timer || noop, clearTimeout: noop,
    requestAnimationFrame: noop };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '..', script), 'utf8'), globals);
  init();
  return window;
}

test('the workspace refreshes the behavior list once after a successful import', async () => {
  for (const ok of [true, false]) {
    const events = [];
    const controls = { prImport: { textContent: 'Add behavior from WAV' } };
    loadRoll('ui/web/pianoroll.js', {
      import_style_wav: async () => ({ ok, name: 'solo', msg: ok ? '' : 'cancelled' }),
      list_behavior_sources: async () => { events.push('duplicate fetch'); return []; }
    }, {
      quillPickBehavior: name => events.push(name),
      quillBehaviorsChanged: () => events.push('refresh')
    }, controls);
    controls.prImport.onclick();
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(events, ok ? ['solo', 'refresh'] : []);
  }
});

test('reference loading, session restore, playback and WAV use the same options', async () => {
  const controls = { prLiveTone: { checked: true }, prPerformance: {value:'classic'},
    prDynamics:{value:'blend'}, prDynamicsLabel:{}, prReferenceNotes:{}, prPerformanceHint:{}, prWav:{} };
  let played, exported;
  const stops = [];
  const page = loadRoll('ui/web/pianoroll.js', {
    stop_playback(n) { stops.push(n); },
    reference_notes: async name => ({ok:name==='solo',notes:[{midi:69,vel:84,start:.1,len:.45}]}),
    play_notes_neural: async (...args) => { played=args; return {ok:true}; },
    export_take: async (...args) => { exported=args; return {ok:true}; }
  }, {quillToast() {}}, controls);
  const roll = page.quillPiano;
  roll.setBehavior('solo');
  controls.prPerformance.value='reference';
  controls.prPerformance.onchange();
  assert.equal(controls.prLiveTone.checked,false);
  assert.equal(controls.prReferenceNotes.hidden,false);
  await controls.prReferenceNotes.onclick();
  const state=roll.getState();
  assert.equal(state.notes[0].vel,84);
  roll.applyState({notes:[]});
  assert.equal(roll.getState().performance,'classic');
  roll.applyState(state);
  roll.play();
  controls.prWav.onclick();
  assert.deepEqual(played.slice(-3,-1),['reference','source']);
  const take=played.at(-1);
  assert.ok(take>stops.at(-1));   // Play outranks the Stop it sends first
  roll.stop();
  assert.ok(stops.at(-1)>take);   // and a later Stop outranks that Play
  assert.equal(exported[3].performance,'reference');
  assert.equal(exported[3].dynamics,'source');
  assert.equal(exported[3].behavior,'solo');
});

for (const script of ['ui/web/pianoroll.js']) {
  test(script + ' retains joined vibrato and shared boundaries through recording and restore', async () => {
    const rec = [
      { midi: 60, start: 0, len: 0.17, art: 'pluck' },
      { midi: 62, start: 0.17, len: 0.17, art: 'vibrato', legato: true },
      { midi: 67, start: 0.34, len: 0.20, art: 'slide' },
    ];
    const { quillPiano: roll } = loadRoll(script, {
      record_start() {}, stop_playback() {}, record_poll: async () => ({ notes: rec }), record_stop: async () => rec,
    });
    roll.record();
    roll.record();
    await Promise.resolve();
    await Promise.resolve();
    const notes = roll.getNotes();
    assert.equal(notes.length, 3);
    assert.equal(notes[1].start + notes[1].len, notes[2].start);
    assert.equal(notes[1].legato, true);
    assert.equal(notes[1].art, 'vibrato');

    for (let bpm = 40; bpm <= 240; bpm++) {
      roll.setBPM(bpm);
      const step = 60 / bpm / 4;
      roll.setNotes(Array.from({ length: 16 }, (_, i) => ({ ...rec[i % 3], start: i * step, len: step })));
      const grid = roll.getNotes();
      for (let i = 1; i < grid.length; i++) {
        assert.equal(Math.round((grid[i-1].start + grid[i-1].len) * 10000), Math.round(grid[i].start * 10000));
      }
      roll.applyState(roll.getState());
      assert.deepEqual(roll.getNotes(), grid);
    }
  });
}


test('desktop MIDI imports retain the initial rest and protect the current roll on cancellation', () => {
  const messages = [];
  const page = loadRoll('ui/web/pianoroll.js', {}, {
    confirm: () => false,
    quillToast: text => messages.push(text),
  });
  const score = {
    notes: [{ midi: 60, start: 0.5, len: 0.25, art: 'vibrato' },
            { midi: 12, start: 1, len: 0.25, art: 'pluck' }],
    input: 2, trimmed: 0, warnings: [],
  };
  page.quillApplyMidi(score, '旋律 1.mid');
  const before = page.quillPiano.getNotes();
  assert.equal(before.length, 1);
  assert.equal(before[0].start, 0.5);
  assert.equal(before[0].vel, 100);
  assert.equal(before[0].art, 'vibrato');
  assert.match(messages[0], /1\/2 notes/);
  page.quillApplyMidi({ ...score, notes: [{ midi: 64, start: 0, len: 1 }] }, 'new.mid');
  assert.deepEqual(page.quillPiano.getNotes(), before);
});

test('Your keys returns Play and WAV to live controls after a recorded behavior', () => {
  const controls = {prLiveTone:{},prPerformance:{value:'classic'},prDynamicsLabel:{},
    prReferenceNotes:{},prPerformanceHint:{},prWav:{}};
  const calls = [];
  const api = {
    stop_playback: n => calls.push(['stop',n]),
    play_notes: (...args) => calls.push(['play',args.at(-1)]),
    export_take: async (...args) => {calls.push(['wav',args[2],args[3]]);return {ok:true};}
  };
  const roll = loadRoll('ui/web/pianoroll.js',api,{},controls).quillPiano;
  roll.setNeural('tone:Motion');
  roll.setNotes([{midi:60,start:0,len:.4,vel:100}]);
  roll.setBehavior('Solo');
  controls.prPerformance.onchange();
  assert.equal(controls.prLiveTone.checked,false);
  roll.setBehavior(null);
  assert.equal(controls.prLiveTone.checked,true);
  assert.equal(controls.prPerformance.disabled,true);
  roll.play();
  controls.prWav.onclick();
  assert.deepEqual(calls.at(-1),['wav','wav',null]);
  assert.equal(calls.at(-2)[0],'play');
  assert.ok(calls.at(-2)[1]>calls.at(-3)[1]);
});

test('Play during recording stops the take without starting playback', async () => {
  let plays=0, saved=false;
  const rec=[{midi:64,start:0,len:.6,vel:80}];
  const api={record_start(){},record_poll:async()=>({notes:rec}),record_stop:async()=>rec,
    play_notes(){plays++;},stop_playback(){}};
  const roll=loadRoll('ui/web/pianoroll.js',api,{quillSessionDirty:now=>{saved=now;}}).quillPiano;
  roll.record();
  await Promise.resolve();
  roll.play();
  await roll.finishRecording();
  assert.equal(roll.isRecording(),false);
  assert.equal(plays,0);
  assert.equal(saved,true);
  assert.equal(roll.getNotes()[0].midi,64);
});

test('preserve recorded timing through restore and both output requests', async () => {
  const rec=[{midi:69,start:.031,len:.391,vel:81,art:'pluck'},
             {midi:73,start:.393,len:.323,vel:99,art:'vibrato',legato:true}];
  let playback, file;
  const controls={prSnapRecording:{checked:true},prLiveTone:{checked:true},trainedSound:{checked:true},prWav:{}};
  const page=loadRoll('ui/web/pianoroll.js',{
    stop_playback(){},record_start(){},record_poll:async()=>({notes:rec}),record_stop:async()=>rec,
    play_notes_neural:async notes=>{playback=notes;return {ok:true};},
    export_take:async notes=>{file=notes;return {ok:true};}
  },{},controls);
  const roll=page.quillPiano;
  roll.applyState({bpm:75,behavior:'solo',neural:'ddsp:Test',snap_recording:false,live_timbre:true});
  roll.record();await roll.finishRecording();
  const state=roll.getState();
  assert.equal(state.snap_recording,false);
  assert.equal(state.live_timbre,true);
  roll.applyState(state);
  roll.play();controls.prWav.onclick();
  for(const notes of [state.notes,playback,file])assert.deepEqual(JSON.parse(JSON.stringify(notes)),rec);
});

test('a fast stop waits for record arm and locks export until the final notes arrive', async () => {
  let arm, stops=0,writes=0;
  const controls={prWav:{}};
  const roll=loadRoll('ui/web/pianoroll.js',{
    stop_playback(){}, record_start:()=>new Promise(resolve=>{arm=resolve;}),
    record_poll:async()=>({notes:[]}),record_stop:async()=>{stops++;return [{midi:62,vel:97,start:0,len:.6}];},
    export_take:async()=>{writes++;return {ok:true};}
  },{},controls).quillPiano;
  roll.record();roll.stop();controls.prWav.onclick();
  assert.equal(stops,0);assert.equal(writes,0);assert.equal(roll.transportState().finishing,true);
  arm(true);await roll.finishRecording();
  assert.equal(stops,1);assert.equal(roll.getNotes()[0].midi,62);
  controls.prWav.onclick();assert.equal(writes,1);
});

test('first launch keeps played timing and cancelling an arm preserves the previous notes', async () => {
  const controls={prSnapRecording:{checked:false}};
  const roll=loadRoll('ui/web/pianoroll.js',{record_start:async()=>false,stop_playback(){}},{},controls).quillPiano;
  assert.equal(roll.getState().snap_recording,false);
  roll.setNotes([{midi:67,start:.25,len:.44,vel:82}]);
  const saved=roll.getNotes();
  roll.record();
  assert.deepEqual(roll.getState().notes,saved);
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(roll.isRecording(),false);
  assert.deepEqual(roll.getNotes(),saved);
});

test('original take, explicit note render, swap, session and quantization use distinct routes', async () => {
  const calls=[];
  const note={midi:64,start:.0812,len:.346,vel:98,art:'vibrato'};
  const controls={prOriginal:{setAttribute(){}},prWav:{},prMidi:{},prSnapRecording:{checked:true}};
  const api={
    stop_playback(){},begin_performance:async()=>true,finish_performance:async()=>({id:'abc',notes:[note]}),
    record_poll:async()=>({notes:[]}),performance_exists:async()=>true,
    play_performance:async id=>{calls.push(id);return {ok:true,dur:1.2};},
    export_take:async (notes,bpm,fmt,opts)=>{calls.push(opts?.recorded_id||'render');return {ok:true};},
  };
  const roll=loadRoll('ui/web/pianoroll.js',api,{},controls).quillPiano;
  const capture=async()=>{roll.record();roll.record();await new Promise(r=>setImmediate(r));};
  await capture();
  assert.equal(roll.getNotes()[0].len,note.len);
  assert.equal(roll.getState().recorded_id,'abc');
  await controls.prWav.onclick();
  await controls.prMidi.onclick();
  roll.syncOriginal(); controls.prOriginal.onclick();
  await controls.prWav.onclick();
  assert.deepEqual(calls,['abc','abc','render']);
  controls.prOriginal.onclick();
  const state=roll.getState();
  roll.setBehavior('other');
  controls.prWav.onclick();
  assert.equal(calls.at(-1),'render');
  roll.applyState(state);await roll.restorePerformance(state);
  assert.equal(roll.getState().use_original,true);
  roll.setNotes([{...note,midi:65}]);
  assert.equal(roll.getState().recorded_id,undefined);
  controls.prSnapRecording.checked=true;
  await capture();
  assert.equal(roll.getState().recorded_id,undefined);
  assert.notEqual(roll.getNotes()[0].start,note.start);
});

test('the linked take survives changes to timbre, controls, edited notes and restart', async () => {
  let tilt=.5;
  const controls={prOriginal:{setAttribute(){}}, prLiveTone:{checked:true}};
  const api={performance_exists:async id=>id==='known',stop_playback(){}};
  const launch=()=>loadRoll('ui/web/pianoroll.js',api,{quillTakeSettings:()=>({tilt})},controls).quillPiano;
  const roll=launch();
  await roll.restorePerformance({recorded_id:'known',use_original:true});
  assert.equal(roll.route(),'Original take');
  tilt=1;
  assert.equal(roll.route(),'Written gestures');
  roll.setNeural('tone:glass');
  roll.setNotes([{midi:72,start:0,len:.6,vel:100}]);
  const session=roll.getState();
  assert.equal(session.original_id,'known');
  assert.equal(session.recorded_id,undefined);
  const next=launch();
  next.applyState(session);
  await next.restorePerformance(session);
  assert.equal(next.usingOriginal(),false);
  controls.prOriginal.onclick();
  assert.equal(next.getState().recorded_id,'known');
  assert.equal(next.getNotes()[0].midi,72);
});

test('Instant written gestures can explicitly switch to Classic without replacing the tone', () => {
  const controls={prLiveTone:{checked:true},prPerformance:{value:'phrase'},prPerformanceHint:{},prReferenceNotes:{},prDynamics:{value:"blend"},prDynamicsLabel:{},prWav:{}};
  let args;
  const api={export_take:async (...a)=>{args=a;return {ok:true};},stop_playback(){}};
  const roll=loadRoll('ui/web/pianoroll.js',api,{},controls).quillPiano;
  roll.setNotes([{midi:65,start:0,len:.4,vel:90}]);
  roll.setNeural('tone:test');
  roll.setBehavior('violin');
  assert.equal(roll.route(),'Written gestures');
  roll.useBehavior();
  assert.equal(roll.route(),'classic');
  controls.prWav.onclick();
  assert.equal(args[2],'wav_neural:tone:test');
  assert.equal(args[3].behavior,'violin');
});

test('a pending Studio edit reaches Python before recording, live playback or export', async () => {
  const tick = () => new Promise(resolve => setImmediate(resolve));
  for (const action of ['record','play','wav','cancel']) {
    const events=[];
    let apply;
    const pending = new Promise(resolve=>{apply=resolve;});
    const controls={prWav:{},prLiveTone:{checked:true},trainedSound:{checked:true}};
    const page=loadRoll('ui/web/pianoroll.js',{
      play_notes_neural: async (...args)=>{events.push(['play',args.at(-3)]);return {ok:true};},
      export_take: async (...args)=>{events.push(['wav',args[3].performance]);return {ok:true};},
      begin_performance: async ()=>{events.push(['record']);return true;},
      finish_performance: async ()=>({notes:[]}), record_poll:async()=>({notes:[]}),
      stop_playback() {}
    }, {quillControlPending:()=>pending},controls);
    const r=page.quillPiano;
    r.setNeural('violin');
    r.setNotes([{midi:69,start:0,len:.2,vel:90}]);
    if(action==='record')r.record();
    else if(action==='wav')controls.prWav.onclick();
    else r.play();
    if(action==='cancel')r.stop();
    assert.deepEqual(events,[]);
    apply();
    await tick();
    assert.deepEqual(events,action==='cancel'?[]:action==='record'?[['record']]:[[action,'keys']]);
    if(action==='record')r.record();
  }
});

test('old feedback cannot unlock an unfinished export or change its label', async () => {
  const timers=[], writes=[];
  const controls={prWav:{textContent:'WAV'},prMidi:{textContent:'Save MIDI'}};
  const page=loadRoll('ui/web/pianoroll.js', {
    export_take:()=>new Promise(resolve=>writes.push(resolve))
  }, {}, controls, (fn, delay)=>{ if(delay===1600)timers.push(fn); });
  const wav=controls.prWav;
  wav.onclick();
  writes[0]({ok:true});
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(wav.textContent,'Saved');
  wav.onclick();
  timers[0](); // The first export's feedback timer has already been dispatched.
  wav.onclick();
  controls.prMidi.onclick();
  assert.equal(writes.length,2);
  assert.equal(wav.textContent,'…');
  assert.equal(page.quillPiano.isExporting(),true);
  writes[1]({ok:false,msg:'cancelled'});
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(wav.textContent,'WAV');
  assert.equal(page.quillPiano.isExporting(),false);
});

test('the export reservation covers pending controls and recovers from bridge errors', async () => {
  let release, calls=0;
  const wait=new Promise(resolve=>{ release=resolve; });
  const controls={prWav:{textContent:'WAV'}};
  const page=loadRoll('ui/web/pianoroll.js', {
    export_take(){calls++;throw Error('closed');}
  }, {quillControlPending:()=>wait}, controls);
  controls.prWav.onclick();
  controls.prWav.onclick();
  assert.equal(calls,0);
  release();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(calls,1);
  assert.equal(page.quillPiano.isExporting(),false);
  assert.equal(controls.prWav.textContent,'WAV');
});
