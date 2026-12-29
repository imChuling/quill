/* The pair selector, transport state, recorded-data previews and keyboard of the main page.
   Assets, playback and saving belong to the app component and the piano roll. */
(() => {
  'use strict';

  // Which timbre and which behavior came from the same recording.
  function pairs(s) {
    const byTone = new Map(), byHand = new Map();
    const have = new Set(s.behaviors.filter(b => b.notes > 0).map(b => b.name));
    for (const t of s.tones) {
      if (!have.has(t.behavior)) continue;
      const trained = t.trained && s.instruments.includes(t.trained);
      byHand.set(t.behavior, trained ? t.trained : 'tone:' + t.name);
      byTone.set('tone:' + t.name, t.behavior);
      if (trained) byTone.set(t.trained, t.behavior);
    }
    for (const id of s.instruments) if (have.has(id) && !byHand.has(id)) { byTone.set(id, id); byHand.set(id, id); }
    return { byTone, byHand };
  }
  // Remember which version of a recording was actually in use. An instant
  // tone and its trained model share a behavior but sound different.
  function pairing(app) {
    let inverse;
    function choose(role, id) {
      inverse = null;
      if (role === 'tone') app.pickTimbre(id);
      else app.pickBehavior(id);
    }
    function swap(catalog) {
      const { pairTimbre: tone, activeBehavior: hand } = app.state;
      const nextHand = catalog.byTone.get(tone);
      let nextTone = catalog.byHand.get(hand);
      if (!nextTone || !nextHand || nextHand === hand) return false;
      if (inverse && inverse.tone === tone && inverse.hand === hand &&
          catalog.byTone.get(inverse.original) === hand) nextTone = inverse.original;
      inverse = { tone: nextTone, hand: nextHand, original: tone };
      app.setPair(nextTone, nextHand);
      return true;
    }
    return { choose, swap };
  }
  const releases = new Map([['violin', .093], ['trumpet', .05], ['glass', .464]]);
  function applyRelease(app) {
    const value = releases.get(app.state.pairTimbre);
    if (value === undefined) return;
    app.adsrVals.r = value;
    app.applyAdsr();
  }
  // Physical positions run from bottom to top. A longer R means less trimming.
  const neutral = {tilt:.5, soften:0, settle:0, body:1, trim:0, monitor:1, depth:.5, rate:.5, slide:.5, pick:.5, air:.5, touch:.5, spread:0};
  const envelopeKeys = {a:'soften', d:'settle', s:'body', r:'trim'};
  const clamp = x => Math.max(0,Math.min(1,x));
  const position = (key, value) => key==='trim' ? 1-value : value;
  const units = {
    spread: v => v ? Math.round(v*78)+' ms' : 'Source',
    depth: v => (2*v).toFixed(2)+'×',
    rate: v => (2**(v-.5)).toFixed(2)+'×',
    slide: v => (2**(2*v-1)).toFixed(2)+'×',
    pick: v => ((v-.5)*12).toFixed(1)+' dB',
    air: v => ((v-.5)*18).toFixed(1)+' dB',
    touch: v => v===.5?'Normal':(v>.5?'Firm ':'Soft ')+Math.round(10*Math.abs(v-.5)),
    tilt: v => ((v-.5)*12).toFixed(1)+' dB',
    monitor: v => v ? (20*Math.log10(v)).toFixed(1)+' dB' : 'Mute',
    soften: v => Math.round(160*v)+' ms',
    settle: v => Math.round(25+950*v)+' ms',
    body: v => ((v-1)*12).toFixed(1)+' dB',
    trim: v => Math.round(100-90*v)+'% tail'
  };
  // The shelf in ui/sound_controls.py, evaluated for display only.
  function shelfDB(v, hz, sr) {
    if(v===.5)return 0;
    const p=Math.exp(-2*Math.PI*1600/sr);
    const k=(10**((v-.5)*.6)-1)*(1+p)*.5;
    const c=Math.cos(2*Math.PI*hz/sr);
    return 10*Math.log10(((1+k)**2+(p+k)**2-2*(1+k)*(p+k)*c)/(1+p*p-2*p*c));
  }

  // Use the Studio controls themselves. Instant keeps its own handlers and values.
  function bindOutputs(stage, app, change) {
    let current=null;
    const field = el => el.dataset.output;
    const value = k => position(k,app.output[k]);
    function edit(el,event) {
      if(el.getAttribute('aria-disabled')==='true')return;
      const k=field(el);
      if(!k)return;
      const start=value(k);
      const set=x=>{
        if(k!==field(el)||el.getAttribute('aria-disabled')==='true')return;
        change(k,position(k,clamp(x)));
      };
      if(event.type==='keydown'){
        const step={ArrowUp:.02,ArrowRight:.02,ArrowDown:-.02,ArrowLeft:-.02,PageUp:.1,PageDown:-.1}[event.key];
        if(!step && !['Home','End','Enter',' '].includes(event.key))return;
        event.preventDefault();event.stopPropagation();
        if(event.key==='Home'||event.key==='End') set(event.key==='Home'?0:1);
        else if(step)set(start+step);
        else if(event.key==='Enter')set(position(k,neutral[k]));
        return;
      }
      if(event.button!==0)return;
      event.preventDefault();event.stopPropagation();
      if(event.type==='dblclick'){
        set(position(k,neutral[k]));
        return;
      }
      const rect=el.dataset.fader ? el.firstChild.getBoundingClientRect() : null;
      const y0=event.clientY;
      const move=e=>{
        if(current!==el||app.state.pairTimbre!==tone)return;
        set(rect ? (rect.bottom-e.clientY)/rect.height : start+(y0-e.clientY)/180);
      };
      const tone=app.state.pairTimbre;
      const finish=e=>{
        el.removeEventListener('pointermove',move);
        el.removeEventListener('pointerup',finish);
        el.removeEventListener('lostpointercapture',finish);
        if(current===el)current=null;
      };
      if(current)return;
      el.setPointerCapture(event.pointerId);
      current=el;
      el.addEventListener('pointermove',move);
      el.addEventListener('pointerup',finish);
      el.addEventListener('lostpointercapture',finish);
      if(rect)move(event);
    }
    const listen=e=>{
      const el=e.target.closest?.('[data-output]');
      if(el)edit(el,e);
    };
    const events=['pointerdown','keydown','dblclick'];
    for(const name of events)stage.addEventListener(name,listen,true);
    return ()=>{for(const name of events)stage.removeEventListener(name,listen,true);};
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { pairs, pairing, applyRelease, neutral, position, units, shelfDB, bindOutputs };
    return;
  }
  const keyName = m => ['C','C♯','D','D♯','E','F','F♯','G','G♯','A','A♯','B'][m % 12] + (Math.floor(m / 12) - 1);


  window.mountQuillWorkspace = app => {
    const selection = pairing(app);
    const doc = document, get = id => doc.getElementById(id), piano = () => window.quillPiano;
    const api = () => window.pywebview && window.pywebview.api;
    const stage = get('stage'), pick = { tone: get('pickTone'), hand: get('pickHand') };
    const ROLE = { tone: 'Timbre', hand: 'Behavior' };
    let catalog = { byTone: new Map(), byHand: new Map() }, lastLib = [], ready = false, frame;

    // The phrase options live in the Advanced drawer, above the comparison.
    const drawer = get('swapPanel'), phrase = get('phraseOptions');
    drawer.querySelector('header').after(phrase);
    phrase.hidden = false;
    get('prPair').onclick = () => { if (drawer.hidden) get('quillSwap').click(); drawer.scrollTop = 0; };

    const roll = () => piano()?.transportState() || {};
    const current = k => k === 'tone' ? app.state.pairTimbre : app.state.activeBehavior;
    const title = (k, id) => k === 'tone' ? app.timbreDisp(id) : id ? app.behDisp(id) : 'Your keys';
    const own = (k, id) => k === 'tone' ? id.startsWith('ddsp:') || app.state.tones.some(t => 'tone:' + t.name === id && !t.builtin) : app.state.behaviors.some(b => b.name === id && !b.builtin);
    // Two different recordings can carry one name, such as the built-in Violin and your own.
    function fullTitle(k, id) {
      const other = k === 'tone' ? 'hand' : 'tone', name = title(k, id), from = catalog.byTone.get(current('tone'));
      return own(k, id) && title(other, current(other)) === name && from !== current('hand') ? name + ' · mine' : name;
    }
    const text = (el, v) => { if (el && el.textContent !== v) el.textContent = v; };

    // ---- transport ----
    function stop() { piano()?.stop(); app.setState({ playing: false, takeRec: false }); sync(); }
    get('play').onclick = () => {
      if (roll().playing || roll().recording) return stop();
      if (!ready || app._loadingTone) return;
      if (piano().getNotes().length) { piano().play(); app.setState({ playing: true }); sync(); }   // Stop is live at once
    };
    get('stop').onclick = stop;
    get('loop').onclick = () => { const v = !roll().loopOn; piano().setLoop(v); app.setState({ loop: v }); };
    get('record').onclick = () => {
      if (roll().recording) return stop();
      if (piano().getNotes().length && !window.confirm('Record a new take? It replaces the notes in the piano roll.')) return;
      if (roll().playing) stop();
      piano().record(); app.setState({ takeRec: true, hasTake: true }); sync();
    };
    const tempo = get('tempo');
    tempo.onchange = () => { app.setTempo(+tempo.value || app.state.tempo); tempo.value = Math.round(app.state.tempo); };
    tempo.onkeydown = e => { if (e.key === 'Enter') tempo.blur(); };
    // After a mouse click the space bar should play, not press the same button again.
    stage.addEventListener('click', e => { if (e.detail) e.target.closest('button')?.blur(); });
    // A focused checkbox or menu would swallow the note keys.
    for (const host of [stage, phrase]) host.addEventListener('change', e => { if (e.target.matches('select,input[type=checkbox]')) e.target.blur(); });
    get('saveForm').onsubmit = e => { e.preventDefault(); app.saveCapture(get('quillToneInput')); };

    // ---- choosing and swapping ----
    function select(k, id) {
      closeMenu();
      if (roll().recording || (current(k) === id && !(k === 'hand' && app._pendingPair))) return;
      if (roll().playing) stop();
      for (const control of Object.values(pick)) {
        control.querySelector('b').getAnimations?.().forEach(a=>a.cancel());
      }
      if (k === 'tone') app._toneFlash = performance.now();
      selection.choose(k, id);
    }
    app.choose = select;
    get('swap').onclick = () => {
      if (roll().recording) return;
      if (roll().playing) stop();
      if (!selection.swap(catalog)) return;
      sync();
      if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
      for (const [k, x] of [['tone', 60], ['hand', -60]]) pick[k].querySelector('b').animate([{ transform: 'translateX(' + x + 'px)', opacity: .35 }, { transform: 'none', opacity: 1 }], { duration: 420, easing: 'cubic-bezier(.22,.61,.36,1)' });
    };
    get('matchTimbre').onclick = () => { const hand = catalog.byTone.get(current('tone')); if (hand) select('hand', hand); };
    get('releaseHint').onclick = () => applyRelease(app);

    // ---- the two menus in the top bar list the same assets as the columns ----
    let menu;
    function closeMenu(focus) {
      if (!menu) return;
      const k = menu.dataset.kind;
      menu.remove(); menu = null; pick[k].setAttribute('aria-expanded', 'false');
      if (focus) pick[k].focus();
    }
    function openMenu(k) {
      const same = menu && menu.dataset.kind === k;
      closeMenu(); if (same) return;
      const all = app.assets, rows = all.behaviorRows;
      const groups = k === 'tone' ? [all.paletteBuiltin, all.paletteMine] : [rows.filter(b => !b.own), rows.filter(b => b.own)];
      menu = doc.createElement('div'); menu.id = 'pairMenu'; menu.dataset.kind = k; menu.setAttribute('role', 'listbox'); menu.setAttribute('aria-label', ROLE[k]);
      groups.forEach((list, i) => {
       if (list.length) { const head = doc.createElement('span'); head.className = 'grp'; head.textContent = i ? 'Mine' : 'Built-in'; menu.append(head); }
       for (const a of list) {
        const b = doc.createElement('button'), name = doc.createElement('b'), tag = doc.createElement('small');
        b.setAttribute('role', 'option'); b.setAttribute('aria-selected', a.on); b.title = a.tip;
        name.textContent = a.label; tag.textContent = k === 'tone' ? a.kind : a.tag; b.append(name, tag); b.onclick = () => a.pick(); menu.append(b);
       }
      });
      const box = pick[k].getBoundingClientRect();
      menu.style.left = box.left + 'px'; menu.style.top = box.bottom + 6 + 'px'; menu.style.minWidth = box.width + 'px';
      menu.onkeydown = e => {
        e.stopPropagation();
        if (e.key === 'Escape' || e.key === 'Tab') return closeMenu(true);
        const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
        if (step) { e.preventDefault(); const opts = [...menu.querySelectorAll('button')]; opts[(opts.indexOf(doc.activeElement) + step + opts.length) % opts.length].focus(); }
      };
      doc.body.append(menu); pick[k].setAttribute('aria-expanded', 'true');
      (menu.querySelector('[aria-selected=true]') || menu.querySelector('button'))?.focus();
    }
    for (const k of ['tone', 'hand']) pick[k].onclick = () => openMenu(k);
    const outside = e => { if (menu && !menu.contains(e.target) && !e.target.closest('.pick')) closeMenu(); };
    doc.addEventListener('pointerdown', outside, true);
    const shut = () => closeMenu();
    window.addEventListener('resize', shut);

    // ---- stored data behind each asset (not a live measurement) ----
    const shown = {}, trace = get('traceNote'), fig = get('handCurve');
    let request = 0;
    function drawNote(rows, index, label) {
      panels.note(rows[index]);
      const note = rows[index], details = [label + ' · source note ' + note.note];
      for (const key of ['pitch', 'energy']) {
        const caption = trace.querySelector('.' + key), svg = caption.nextElementSibling;
        const samples = note[key], pitch = key === 'pitch';
        caption.toggleAttribute('data-missing', !samples);
        svg.replaceChildren();
        if (!samples) { details.push(key + ' unavailable'); continue; }
        // Shared time axis. Expand only for excursions outside the base scale.
        const limit = Math.max(pitch ? 50 : 2, ...samples.map(Math.abs));
        const path = doc.createElementNS('http://www.w3.org/2000/svg', 'path');
        path.setAttribute('d', 'M' + samples.map((v, i) =>
          (100 * i / (samples.length - 1)).toFixed(3) + ' ' + (12 - 10 * v / limit).toFixed(3)).join('L'));
        svg.append(path);
        details.push(pitch ? 'Pitch ±' + limit.toFixed(1) + ' cents' : 'Relative energy ±' + limit.toFixed(2));
      }
      text(trace.querySelector('.traceIndex'), (index + 1) + '/' + rows.length);
      trace.disabled = rows.length === 1;
      trace.title = details.join(' · ') + (trace.disabled ? '' : ' · Click for next example');
      trace.setAttribute('aria-label', trace.title);
      trace.onclick = () => drawNote(rows, (index + 1) % rows.length, label);
      trace.hidden = false;
      fig.setAttribute('data-curves', '');
    }
    function preview(k, id) {
      const name = k === 'tone' ? app.state.tones.find(t => 'tone:' + t.name === id || t.trained === id)?.name || '' : id;
      if (!api() || shown[k] === name) return;
      shown[k] = name;
      if (k === 'hand') {
        const token = ++request;
        const item = app.assets.behaviorRows.find(b => b.id === id);
        panels.note(null);
        trace.hidden = true;
        trace.onclick = null;
        trace.querySelectorAll('svg').forEach(svg => svg.replaceChildren());
        fig.removeAttribute('data-curves');
        text(fig.querySelector('figcaption'), item?.tip || '');
        if (!name || !api().behavior_preview) return;
        api().behavior_preview(name).then(rows => {
          if (stage.isConnected && token === request && rows?.length) drawNote(rows, 0, item?.label || name);
        }).catch(() => {});
        return;
      }
      const path = get('toneHarm').firstElementChild;
      path.setAttribute('d', ''); text(get('toneCap'), '');
      if (!name || !api().asset_preview) return;
      api().asset_preview(name, k).then(data => {
        if (!stage.isConnected || shown[k] !== name || !data?.length) return;
        const n = data[0].length, peak = data[0].map((_, i) => Math.max(...data.map(r => r[i]))), top = Math.max(...peak) || 1, row = peak.map(v => v / top);
        path.setAttribute('d', row.map((v, i) => 'M' + (100 * (i + .5) / n).toFixed(2) + ' 100V' + (100 - 90 * v).toFixed(2)).join(''));
        text(get('toneCap'), 'harmonics 1 to ' + n);
      }).catch(() => {});
    }

    const seen = {};
    function reveal(k, id) {   // scroll the chosen asset into its own list only
      if (seen[k] === id) return;
      const host = get(k === 'tone' ? 'mine' : 'hands'), el = host.querySelector('[data-on=true]');
      if (!el || el.dataset.id !== id) return;   // not drawn yet
      seen[k] = id;
      const a = host.getBoundingClientRect(), b = el.getBoundingClientRect(), scale = a.height / host.offsetHeight || 1;
      if (b.top < a.top) host.scrollTop -= (a.top - b.top) / scale + 4;
      else if (b.bottom > a.bottom) host.scrollTop += (b.bottom - a.bottom) / scale + 4;
    }
    // The mix controls live on the existing instrument, separate from the stored
    // spectrum and gesture parameters. Coalesce quick drags into complete snapshots.
    function sendOutput() {
      app.writeControl('output','set_output',{...app.output});
    }
    function change(k, v) {
      const n=Math.round(clamp(v)*1e6)/1e6;
      if(app.output[k]===n)return;
      app.output[k]=n;
      sendOutput();
      sync();
      app.saveSessionSoon();
    }
    const rack=doc.createElement('section');
    rack.id='mixRack';
    rack.className='card';
    rack.hidden=true;
    rack.innerHTML=`<div class="head"><h2>Reference</h2><em id="scopeState"></em>
      <span class="sp"></span><span class="evidence"></span>
      <button class="mini paper" id="closeRack" type="button">Close</button></div>
      <div class="plots"><div></div><div></div><div></div></div>`;
    stage.querySelector('.roll').append(rack);
    get('voiceHand').onclick=()=>pick.hand.click();
    const envelope=stage.querySelector('.amp .in');
    const reset=get('shapeReset');
    reset.onclick=()=>{
      Object.assign(app.output,neutral,{monitor:app.output.monitor});
      sendOutput();sync();app.saveSessionSoon();
    };
    const dial=name=>stage.querySelector('[data-knob="'+name+'"]');
    const monitor=get('monitorGain');
    const unbind=bindOutputs(stage,app,change);
    const routeButton=get('keyRoute'),live=get('prLiveTone');
    routeButton.onclick=()=>{
      if(live.disabled || routeButton.disabled)return;
      live.click();
      sync();
    };
    const evidence=rack.querySelector('.evidence');
    get('useHand').onclick=()=>{piano()?.useBehavior();sync();};
    function accessible(name, show, tip){
      const el=dial(name),host=el.closest('.dial');
      host.classList.toggle('unavailable',!show);
      el.tabIndex=show?0:-1;
      el.setAttribute('aria-disabled',String(!show));
      host.title=tip;
    }
    function setDial(el,k,v,str) {
      el.dataset.output=k;
      el.firstElementChild.style.transform='translateX(-50%) rotate('+(-135+270*v)+'deg)';
      text(el.parentElement.querySelector('.num'),str);
      el.setAttribute('aria-valuenow',String(Math.round(v*100)));
      el.setAttribute('aria-valuetext',str);
    }
    function paintStudio(ddsp,loading,hand,manual,route,busy,caps) {
      const o=app.output;
      setDial(monitor,'monitor',o.monitor,units.monitor(o.monitor));
      const scope=route==='Live keys'?'Keys + roll':'Keys only';
      const original=route==='Original take';
      routeButton.hidden=!ddsp;
      routeButton.disabled=loading||busy||live.disabled||original;
      routeButton.setAttribute('aria-pressed',String(route==='Live keys'));
      text(routeButton,original?'Original take':scope);
      routeButton.title=original?'Use Play notes to edit the sound.':live.disabled?'The roll uses the live keyboard sound.':
        route==='Live keys'?'Switch the roll and WAV export to the selected phrase mode.':
        'Use the keyboard sound and envelope for the roll and WAV export.';
      get('envScope').hidden=ddsp;
      text(get('envScope'),hand&&!manual?'Release · keys':'ADSR · pick');
      text(get('scopeState'),ddsp?'DDSP · '+(original?'Original take':scope):'Instant');
      text(get('filterScope'),ddsp?'DDSP':'tone');
      text(stage.querySelector('.tilt-display .scale-title'),ddsp?'High shelf · 1.6 kHz':'Filter response · spectral tilt');
      reset.hidden=!ddsp;
      reset.disabled=loading;
      const curve=app.refsMap.tiltCanvasRef;
      if(curve)curve.title=ddsp?'Gain relative to the original DDSP sound. Center is flat.':'Instant brightness and air settings';
      const controls = [
        ['brightness','tilt','High shelf on new notes and renders.','Harmonic tilt in the spectral instrument.'],
        ['noise','air','DDSP noise level. Clean and Balanced remain in Advanced.','Spectral noise level.'],
        ['pick','pick','Attack gain over the first 65 ms.','Attack gain over 65 ms and residual shape. Original gain at 0.62.'],
        ['vibdepth','depth','Scale measured vibrato. Above 1×, add manual vibrato on straight sustained notes.','Vibrato request and wheel range.'],
        ['vibrate','rate','Scale the vibrato speed on new notes.','Oscillator vibrato rate.'],
        ['gsens','slide','Scale slide time. Above 1×, glide into connected notes.','Glide time for written and manual slides.'],
        ['strum','spread','Stagger recognized live strums or grouped Strum notes. Source keeps the original timing.','Spacing between clustered keys and written strums.'],
        ['artint','touch','Subtle change in velocity response around MIDI velocity 80. Center is neutral.','Gesture intensity on new notes.']
      ];
      for(const [name,k,tip,instantTip] of controls){
        const el=dial(name);
        const gesture=!ddsp && hand && !manual && (name==='vibrate'||name==='vibdepth');
        if(gesture)el.dataset.gesture='1';
        else delete el.dataset.gesture;
        const insert=ddsp && !(hand && name==='artint');
        const enabled=ddsp ? !loading : name==='noise'?caps.noise!==false:
          name==='gsens'?(!hand||manual):true;
        accessible(name,enabled,insert?tip+' Double-click to reset.':gesture?
          (name==='vibrate'?'Scale vibrato cycles in the recording.':'Scale recorded vibrato. Above 1× can add vibrato on straight notes.'):instantTip);
        if(!ddsp && (name==='vibdepth'||name==='vibrate'))app.paintKnob(name);
        if(insert)setDial(el,k,o[k],units[k](o[k]));
        else if(el.dataset.output){
          delete el.dataset.output;
          el.removeAttribute('aria-valuetext');
          app.paintKnob(name);
        }
      }
      const descriptions={
        a:'Soft attack on detached notes. Legato retains its crossfade.',
        d:'Settle time to Body. Lower S below 0 dB to hear it.',
        s:'Body level relative to the attack.',
        r:'Amount of natural tail retained after key or pedal release.'
      };
      for(const f of envelope.querySelectorAll('.fader')) {
        const id=f.dataset.fader,k=envelopeKeys[id];
        const inactive=loading||(!ddsp&&hand&&!manual&&id!=='r');
        if(ddsp)f.dataset.output=k;
        else delete f.dataset.output;
        f.classList.toggle('unavailable',inactive);
        f.setAttribute('aria-disabled',String(inactive));
        f.tabIndex=inactive?-1:0;
        f.title=ddsp?descriptions[id]+' Double-click to reset.':inactive?'Follows the recorded behavior.':f.getAttribute('aria-label');
        const v=ddsp?position(k,o[k]):app.adsrVals[id];
        const label=ddsp?units[k](o[k]):Math.round(v*100)+'%';
        f.setAttribute('aria-valuetext',label);
        f.setAttribute('aria-valuenow',String(Math.round(v*100)));
        f.querySelector('b').style.height=100*v+'%';
        f.querySelector('i').style.bottom=100*v+'%';
        if(ddsp)f.title=label+' · '+f.title;
      }
      app.drawTilt();
      app.drawAdsr();
    }
    app.shelfDB=shelfDB;
    window.quillControlPending=()=>app._writes?.size ?
      Promise.all([...app._writes.values()].map(entry=>entry.done)) : null;
    const panels = window.attachPanels(stage,app,api);
    let controlMode, requestedDevices = false;
    function showControls(ddsp, loading, p) {
      const s = app.state, hand = !!s.activeBehavior, tech = app._techniques;
      const caps = app._toneCaps?.id === s.pairTimbre ? app._toneCaps : {};
      const route = piano()?.route?.() || '';
      const manual = route === 'Written gestures';
      const toggle = get('useHand');
      toggle.hidden = !hand || !manual || loading;
      toggle.disabled = !!(p.playing || p.recording || p.finishing || !s.behReady);
      text(get('prPair'), app.rollPairLabel());
      const mode = JSON.stringify([ddsp, loading, s.pairTimbre, s.activeBehavior, caps, tech, route,
        app.output, app.poly, !!p.recording, !!p.playing, !!p.finishing]);
      if (controlMode === mode) return;
      controlMode = mode;
      stage.dataset.engine = ddsp ? 'ddsp' : 'instant';
      paintStudio(ddsp,loading,hand,manual,route,p.recording||p.playing||p.finishing,caps);
      accessible('master',true,'Live gain before limiting. Included in future recordings. Use Monitor for listening.');
      const measured = Number(tech?.vibrato);
      evidence.hidden = !ddsp;

      text(evidence,measured>0 ? measured+' vibrato examples' : 'Depth above 1× adds vibrato on straight notes.');
    }

    let guideMode;
    function sync() {
      const s = app.state, p = roll(), wait = !!p.finishing || !piano() || !api() || (!app._sessionReady && !app._restored) || app._restoring;
      const lib = [s.tones, s.behaviors, s.instruments];
      if (lib.some((v, i) => v !== lastLib[i])) { lastLib = lib; catalog = pairs(s); delete shown.tone; delete shown.hand; delete seen.tone; delete seen.hand; closeMenu(); }
      text(get('voiceHand'), title('hand', s.activeBehavior));
      get('voiceHand').disabled = pick.hand.disabled;
      if (!wait && !requestedDevices && !s.devices?.engine?.voices) {
        requestedDevices = true;
        app.fetchDevices();
      }
      text(get('voiceLimit'), String(s.devices?.engine?.voices || '—'));
      const loading = app._loadingTone || (!s.pairTimbre.startsWith('tone:') && app._liveProxy !== s.pairTimbre);
      for (const k of ['tone', 'hand']) {
        const id = current(k), name = fullTitle(k, id);
        text(pick[k].querySelector('b'), name); pick[k].title = ROLE[k] + ': ' + name;
        pick[k].setAttribute('aria-label', ROLE[k] + ': ' + name + '. Choose another.');
        pick[k].disabled = wait || !!p.recording;
        preview(k, id); reveal(k, id);
      }
      text(pick.tone.querySelector('.kind'), loading ? 'Loading' : s.pairTimbre.startsWith('tone:') ? 'Instant' : s.usingModel ? 'DDSP' : 'Preview');
      text(get('quillToneName'), title('tone', s.pairTimbre));
      const paint = { violin: [[176,106,82],[106,58,44]], trumpet: [[216,185,116],[138,106,46]], glass: [[169,194,196],[74,87,89]] };
      app._renderCols = s.pairTimbre.startsWith('tone:') ? null : paint[s.pairTimbre] || [[126,200,201],[63,106,107]];
      stage.toggleAttribute('data-locked', wait || !!p.recording);

      const unsaved = s.pairTimbre === 'tone:_last_capture';
      get('saveForm').toggleAttribute('data-unsaved', unsaved);
      const from = catalog.byTone.get(s.pairTimbre), to = catalog.byHand.get(s.activeBehavior);
      const crossed = !!(from && to && s.activeBehavior !== from), swap = get('swap');
      swap.disabled = wait || !!p.recording || !crossed;
      swap.title = crossed ? 'Exchange the two recordings' : 'Choose a timbre and a behavior from two different recordings to swap them';
      get('matchTimbre').hidden = !from || s.activeBehavior === from;
      get('matchTimbre').title = 'Use the behavior recorded with ' + title('tone', s.pairTimbre);
      const ddsp = !!s.usingModel && !s.pairTimbre.startsWith('tone:') && s.liveProxy === s.pairTimbre;
      showControls(ddsp, loading || wait, p);
      panels.sync(s.pairTimbre,s.activeBehavior,loading || wait);
      piano()?.syncOriginal?.();
      const original=get('prOriginal');
      const mode=original && !original.hidden ? original.getAttribute('aria-pressed') : null;
      if(mode!==guideMode && !s.guide && app.defaultGuide)text(stage.querySelector('.guide'), app.defaultGuide());
      guideMode=mode;
      get('prMidi').title=mode==='true'?'Save recorded MIDI events including wheel and pedal.':
        'Save the written notes only. Wheel and pedal are available with Original take.';
      const r = releases.get(s.pairTimbre), hint = get('releaseHint');
      hint.hidden = ddsp || r === undefined || Math.abs(app.adsrVals.r - r) < 1e-3;
      if (!hint.hidden) { text(hint, title('tone', s.pairTimbre) + ' release · ' + Math.round(50 + 1400 * r) + ' ms'); hint.title = 'Set Release to the value suggested for this instrument'; }

      ready = !wait && !loading && s.behReady !== false;
      text(get('ready'), p.finishing ? 'Saving notes' : wait ? 'Starting' : !app._sessionReady ? 'Autosave paused' : app.recording || app._capActive ? 'Capturing' : p.recording ? 'Recording MIDI' :
        p.renderWait ? 'Rendering' : p.playing ? 'Playing' : app._pendingPair ? 'Extracting the behavior' : loading ? 'Loading timbre' : !ready ? 'Loading behavior' : 'Timbre ready');
      get('ready').dataset.ready = String(!!ready);

      const notes = piano()?.getNotes() || [], end = notes.reduce((v, n) => Math.max(v, n.start + n.len), 0);
      text(get('meter'), notes.length ? notes.length + (notes.length === 1 ? ' note, ' : ' notes, ') + end.toFixed(1) + ' s' : '');
      get('rollEmpty').hidden = !!notes.length || !!p.recording || wait;
      const busy = !!(p.playing || p.recording), playable = !!notes.length || piano()?.usingOriginal?.();
      get('play').dataset.on = !!p.playing; get('play').disabled = !busy && (!ready || !playable);
      get('stop').disabled = !busy;
      get('record').setAttribute('aria-pressed', !!p.recording); get('record').disabled = !ready && !p.recording;
      get('loop').setAttribute('aria-pressed', !!p.loopOn); get('loop').disabled = wait;
      for (const id of ['prOpen', 'prClear', 'prMidi', 'prWav']) {
        const b = get(id);
        const saving = (id === 'prWav' || id === 'prMidi') && piano()?.isExporting?.();
        b.disabled = wait || !!p.recording || !!saving || (id !== 'prOpen' && !playable) || (id === 'prWav' && !ready);
      }
      if (doc.activeElement !== tempo && +tempo.value !== Math.round(s.tempo)) tempo.value = Math.round(s.tempo);
    }

    // ---- keyboard ----
    const keyboard = get('keys'), keys = new Map(), pointers = new Map(), held = new Set();
    let white = 0;
    for (let m = 48; m <= 84; m++) {
      const key = doc.createElement('button'), sharp = [1, 3, 6, 8, 10].includes(m % 12);
      key.className = sharp ? 'sharp' : 'natural';
      key.style.left = ((white - (sharp ? .3 : 0)) * 100 / 22) + '%';
      key.dataset.pitch = m; key.tabIndex = m === 60 ? 0 : -1; key.setAttribute('aria-label', keyName(m));
      const map = app.keymap(), letter = Object.keys(map).find(a => map[a] === m);
      key.innerHTML = (letter ? '<b>' + letter.toUpperCase() + '</b>' : '') + (m % 12 === 0 ? '<small>' + keyName(m) + '</small>' : '');
      key.onkeydown = e => {
        if ((e.key === 'Enter' || e.key === ' ') && !e.repeat) { e.preventDefault(); e.stopPropagation(); press('keyboard', m); }
        const to = keys.get(m + ({ ArrowRight: 1, ArrowLeft: -1 }[e.key] || 0));
        if (to && to !== key) { key.tabIndex = -1; to.tabIndex = 0; to.focus(); }
      };
      key.onkeyup = e => { if (e.key === 'Enter' || e.key === ' ') lift('keyboard'); };
      key.onblur = () => lift('keyboard');
      keys.set(m, key); keyboard.append(key); if (!sharp) white++;
    }
    function press(id, m) {
      if (!ready || !keys.has(m) || pointers.get(id) === m) return;
      const prev = pointers.get(id);
      if (!app.activeMidi.has(m)) { held.add(m); app.noteOn(m); }
      pointers.set(id, m);
      if (prev !== undefined) drop(prev);
    }
    function drop(m) { if (held.has(m) && ![...pointers.values()].includes(m)) { app.noteOff(m); held.delete(m); } }
    function lift(id) { const m = pointers.get(id); pointers.delete(id); if (m !== undefined) drop(m); }
    function release() { for (const id of [...pointers.keys()]) lift(id); }
    keyboard.onpointerdown = e => {
      const el = e.target.closest('[data-pitch]');
      if (e.button !== 0 || !el) return;
      e.preventDefault();
      keyboard.setPointerCapture(e.pointerId); press(e.pointerId, +el.dataset.pitch);
    };
    keyboard.onpointermove = e => {
      if (!pointers.has(e.pointerId)) return;
      const el = doc.elementFromPoint(e.clientX, e.clientY)?.closest('#keys [data-pitch]');
      if (el) press(e.pointerId, +el.dataset.pitch);
    };
    keyboard.onpointercancel = keyboard.onpointerup = keyboard.onlostpointercapture = e => lift(e.pointerId);
    window.addEventListener('blur', release);
    function paint() {
      if (!doc.hidden) keys.forEach((el, m) => el.classList.toggle('down', app.activeMidi.has(m)));
      frame = requestAnimationFrame(paint);
    }
    app.syncWorkspace = sync;
    const timer = setInterval(sync, 180);
    sync(); paint();
    return () => { unbind(); delete window.quillControlPending; panels.dispose(); delete app.syncWorkspace; clearInterval(timer); cancelAnimationFrame(frame); release(); closeMenu(); window.removeEventListener('blur', release); window.removeEventListener('resize', shut); doc.removeEventListener('pointerdown', outside, true); };
  };
})();
