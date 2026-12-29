const test = require('node:test');
const assert = require('node:assert/strict');
const {pairs, pairing, applyRelease} = require('../ui/web/workspace.js');

function workspace() {
  const state = {
    tones: [{name: 'take1', behavior: 'bow', trained: 'ddsp:take1'},
            {name: 'take2', behavior: 'breath'}],
    instruments: ['ddsp:take1', 'violin', 'trumpet', 'glass'],
    behaviors: ['bow', 'breath', 'glass', 'trumpet', 'violin'].map(name => ({name, notes: 3})),
    pairTimbre: 'violin', activeBehavior: ''
  };
  const writes = [];
  const app = {
    state, adsrVals: {a:.1, d:.2, s:.6, r:.25},
    pickTimbre(id) { state.pairTimbre = id; },
    pickBehavior(id) { state.activeBehavior = id; },
    setPair(t,b) { this.pickTimbre(t); this.pickBehavior(b); },
    applyAdsr() { writes.push(this.adsrVals.r); }
  };
  return {app, state, writes, selection: pairing(app), catalog: pairs(state)};
}

test('changing timbre preserves Your keys, an explicit behavior and a custom release', () => {
  const {state, selection, catalog, app, writes} = workspace();
  for (const hand of ['', 'breath', 'violin', '']) {
    selection.choose('hand', hand);
    for (const tone of catalog.byTone.keys()) {
      selection.choose('tone', tone);
      assert.equal(state.activeBehavior, hand);
      assert.equal(state.pairTimbre, tone);
      assert.equal(app.adsrVals.r, .25);
    }
  }
  assert.deepEqual(writes, []);
});

test('manual selection in either order and Swap reach the same pair', () => {
  const {catalog} = workspace();
  for (const [tone, own] of catalog.byTone) {
    for (const [hand, target] of catalog.byHand) {
      if (hand === own) continue;
      const a = workspace(), b = workspace(), c = workspace();
      a.app.setPair(tone, hand);
      assert.equal(a.selection.swap(catalog), true);
      b.selection.choose('tone', target);
      b.selection.choose('hand', own);
      c.selection.choose('hand', own);
      c.selection.choose('tone', target);
      for (const other of [b, c]) {
        assert.deepEqual(a.state, other.state);
        assert.deepEqual(a.app.adsrVals, other.app.adsrVals);
      }
      assert.equal(a.selection.swap(catalog), true);
      assert.equal(a.state.pairTimbre, tone);
      assert.equal(a.state.activeBehavior, hand);
    }
  }
});

test('an unpaired, empty or same-source selection cannot swap', () => {
  const {selection, catalog, app, state} = workspace();
  for (const [tone, hand] of [['glass',''], ['violin','violin'], ['tone:take1','bow'],
                              ['tone:_last_capture','bow'], ['violin','missing']]) {
    app.setPair(tone, hand);
    assert.equal(selection.swap(catalog), false);
    assert.deepEqual([state.pairTimbre, state.activeBehavior], [tone, hand]);
  }
});

test('a manual choice or a missing model invalidates the reverse swap', () => {
  const {app, state, selection, catalog} = workspace();
  app.setPair('tone:take1', 'breath');
  selection.swap(catalog);
  selection.choose('hand', 'glass');
  selection.choose('hand', 'bow');
  selection.swap(catalog);
  assert.equal(state.pairTimbre, 'ddsp:take1');
  selection.swap(catalog);
  state.instruments.shift();
  selection.swap(pairs(state));
  assert.equal(state.pairTimbre, 'tone:take1');
});

test('explicit release presets change only R, and only for supported instruments', () => {
  const {app, state, selection, writes} = workspace();
  selection.choose('hand', 'bow');
  for (const tone of ['violin','trumpet','glass','ddsp:take1','tone:take2']) {
    selection.choose('tone', tone);
    applyRelease(app);
    assert.equal(state.activeBehavior, 'bow');
    assert.equal(state.pairTimbre, tone);
  }
  assert.deepEqual(writes, [.093, .05, .464]);
  assert.deepEqual(app.adsrVals, {a:.1, d:.2, s:.6, r:.464});
});

// Exercise the actual desktop handlers with a controlled bridge and piano roll.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
function desktop(load) {
  const html = fs.readFileSync(path.join(__dirname, '../ui/web/quill.dc.html'), 'utf8');
  const code = html.slice(html.indexOf('  pickTimbre(id){'), html.indexOf('  toastHost(){'));
  const live = {checked:true};
  const document = {getElementById: id => id === 'prLiveTone' ? live : null};
  const roll = {syncPerformance(){}, setNeural(id){this.tone=id;}, setBehavior(id){this.hand=id;}};
  const window = {quillPiano:roll, pywebview:{api:{set_live_behavior:load}}};
  const App = vm.runInNewContext('(class Desktop {'+code+'})', {window,document});
  const app = Object.assign(new App(), {
    state:{activeBehavior:'bow'}, _matchedId:'ddsp:old', _pairNow:'ddsp:old',
    swap:{paint(){}, notes(){}, trained:()=>true}, setState(values){Object.assign(this.state, values);},
    saveSessionSoon(){}, keyStatus(){}, guide(){}, toast(){}
  });
  return {app, roll, live};
}

test('leaving a trained model gives the same playback route in either order', () => {
  for (const first of ['hand','tone','pair']) {
    const {app,roll,live} = desktop(async ()=>({ok:true,ready:true}));
    if (first==='pair') app.setPair('glass','violin');
    else if (first==='hand') {app.pickBehavior('violin'); app.pickTimbre('glass');}
    else {app.pickTimbre('glass'); app.pickBehavior('violin');}
    assert.deepEqual([roll.tone, roll.hand,live.checked],['glass','violin',false]);
  }
});

test('a late failure cannot clear a newer choice, a current failure clears the roll too', async () => {
  let reject;
  const {app,roll} = desktop(id => id==='old' ? new Promise((_,r)=>{reject=r;}) :
      Promise.resolve(id==='bad' ? {ok:false} : {ok:true,ready:true}));
  app.pickBehavior('old');
  app.pickBehavior('bow');
  reject(new Error('stale'));
  await new Promise(resolve=>setImmediate(resolve));
  assert.deepEqual([app.state.activeBehavior,roll.hand],['bow','bow']);
  app.pickBehavior('bad');
  await new Promise(resolve=>setImmediate(resolve));
  assert.deepEqual([app.state.activeBehavior,roll.hand,app.state.behReady],['',null,true]);
});

test('Your keys updates the visible selection before the next timer tick', () => {
  const {app,roll,live}=desktop(async()=>({ok:true,ready:true}));
  live.checked=false;
  let visible;
  app.syncWorkspace=()=>{visible=[app.state.activeBehavior,roll.hand,live.checked];};
  app.pickBehavior('');
  assert.deepEqual(visible,['',null,true]);
});
