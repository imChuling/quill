/* The roll owns the editable score and a link to the original performance.
   Playback and export must agree on which one is selected. The workspace
   owns the instrument pair and the list of available behaviors. */
(function () {
  function init() {
    const cv = document.getElementById('prCanvas');
    if (!cv) return false;
    const ctx = cv.getContext('2d');
    const SNAP = 0.25, KEYW = 42;
    const PITCH_LO = 21, PITCH_HI = 108;              // total scrollable range A0..C8
    const dpr = window.devicePixelRatio || 1;
    let bpm = 120;
    let VIEW_ROWS = 24;                               // number of visible pitch rows, adjusted by fit() to the canvas height
    let viewLen = 8;                                  // visible beats
    let BPB = 4;                                       // beats per bar (time signature 2/4, 3/4, 4/4, 6/4...)
    let viewStart = 0, viewStartTarget = 0;          // horizontal viewport start (beats): current/target
    let viewLo = 48, viewLoTarget = 48;              // vertical viewport bottom MIDI (float, eased): current/target
    let notes = [], drag = null, preview = -1;
    let playing = false, recording = false, recHeadBeat = -1, playBeat = 0;
    let t0 = 0, recT0 = 0, timers = [], renderRAF = null;
    let renderWait = false;   // neural playback: the audio is rendered first, the playhead waits at 0 until it starts

    const api = () => window.pywebview && window.pywebview.api;
    // notify the main page that the session changed (the main page debounces and persists)
    const dirty = (immediate = false) => { if (window.quillSessionDirty) { try { window.quillSessionDirty(immediate === true); } catch (e) {} } };
    const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
    const gridX = () => cv.width - KEYW * dpr;
    const rowH = () => cv.height / VIEW_ROWS;
    const topF = () => viewLo + VIEW_ROWS - 1;        // top visible MIDI (float)
    const yOfMidi = (m) => (topF() - m) * rowH();
    const midiOfY = (py) => Math.round(topF()) - Math.floor(py / rowH());
    const xOfBeat = (b) => KEYW * dpr + ((b - viewStart) / viewLen) * gridX();
    const beatOfX = (px) => viewStart + ((px - KEYW * dpr) / gridX()) * viewLen;
    const isBlack = (m) => [1, 3, 6, 8, 10].includes(((m % 12) + 12) % 12);
    const snap = (b) => Math.round(b / SNAP) * SNAP;
    function articulationOf(note) {
      if (note.art === 'vibrato' && note.legato === true) return { art: 'vibrato', legato: true };
      return { art: note.art || 'pluck' };
    }
    function toSeconds(note) {
      // Round shared boundaries once so adjacent grid notes remain adjacent at every BPM.
      const ticks = beat => Math.round(beat * 60 / bpm * 10000);
      const start = ticks(note.start);
      const end = ticks(note.start + note.len);
      return { midi: note.midi, start: start / 10000, len: Math.max(1, end - start) / 10000,
               vel: note.vel, ...articulationOf(note) };
    }
    const velColor = (v) => { const t = clamp(v / 127, 0, 1); return `hsl(${44 - t * 16},${52 + t * 32}%,${50 + t * 16}%)`; };
    const lastEnd = () => notes.length ? Math.max.apply(null, notes.map(n => n.start + n.len)) : 0;
    const timelineBeats = () => Math.max(viewLen, lastEnd() + 4, recHeadBeat + 2);
    const maxViewLo = () => PITCH_HI - VIEW_ROWS + 1;

    // centre the vertical viewport on the range of the notes
    function centerOnNotes() {
      if (!notes.length) { viewLoTarget = 48; return; }
      const lo = Math.min.apply(null, notes.map(n => n.midi)), hi = Math.max.apply(null, notes.map(n => n.midi));
      viewLoTarget = clamp(Math.round((lo + hi) / 2 - VIEW_ROWS / 2), PITCH_LO, maxViewLo());
    }
    // horizontally follow the play/record head: only set the target, the render loop eases toward it
    function followHead(beat) {
      const t = beat - viewLen * 0.6;
      if (t > viewStartTarget) viewStartTarget = Math.max(0, t);
    }

    // ---- Render loop: playhead, viewport easing, redraw ----
    function renderLoop() {
      if (playing) { playBeat = renderWait ? 0 : (performance.now() - t0) / 1000 / (60 / bpm); if (playBeat > (originalEnd || lastEnd() + 0.12)) { if (loopOn && notes.length) { play(); return; } stop(); } else followHead(playBeat); }
      if (recording === true) { recHeadBeat = (performance.now() - recT0) / 1000 / (60 / bpm); followHead(recHeadBeat); }
      let moving = false;
      viewStart += (viewStartTarget - viewStart) * 0.25; if (Math.abs(viewStartTarget - viewStart) < 0.003) viewStart = viewStartTarget; else moving = true;
      viewLo += (viewLoTarget - viewLo) * 0.25; if (Math.abs(viewLoTarget - viewLo) < 0.01) viewLo = viewLoTarget; else moving = true;
      draw();
      if (playing || recording === true || moving) renderRAF = requestAnimationFrame(renderLoop); else renderRAF = null;
    }
    function kick() { if (!renderRAF) renderRAF = requestAnimationFrame(renderLoop); }

    function fit() {
      const r = cv.getBoundingClientRect();
      cv.width = Math.max(1, r.width * dpr); cv.height = Math.max(1, r.height * dpr);
      const rows = VIEW_ROWS;
      VIEW_ROWS = clamp(Math.round((r.height) / 12), 12, 30);   // row height ~12px
      const shift = Math.floor(rows / 2) - Math.floor(VIEW_ROWS / 2);   // keep the same pitch in the middle, however often the size changes
      viewLo += shift; viewLoTarget += shift;
      viewLo = clamp(viewLo, PITCH_LO, maxViewLo()); viewLoTarget = clamp(viewLoTarget, PITCH_LO, maxViewLo());
      draw();
    }

    // keyboard column: white keys continuous, black keys short and inset, colours match the bottom keyboard
    function drawKeyboard() {
      const kw = KEYW * dpr, H = cv.height, rh = rowH();
      const wg = ctx.createLinearGradient(0, 0, kw, 0);
      wg.addColorStop(0, '#f4eee4'); wg.addColorStop(1, '#e2d8c0');
      ctx.fillStyle = wg; ctx.fillRect(0, 0, kw, H);
      const m0 = Math.floor(viewLo) - 1, m1 = Math.ceil(topF()) + 1;
      ctx.strokeStyle = 'rgba(120,100,60,.32)'; ctx.lineWidth = dpr;
      for (let m = m0; m <= m1; m++) {
        const pc = ((m % 12) + 12) % 12, y = yOfMidi(m);
        let ly = null;
        if (pc === 0 || pc === 5) ly = y + rh; else if (isBlack(m)) ly = y + rh / 2;
        if (ly !== null) { ctx.beginPath(); ctx.moveTo(0, ly); ctx.lineTo(kw, ly); ctx.stroke(); }
      }
      const bw = kw * 0.6, bg = ctx.createLinearGradient(0, 0, bw, 0);
      bg.addColorStop(0, '#2a2418'); bg.addColorStop(1, '#141009');
      for (let m = m0; m <= m1; m++) if (isBlack(m)) {
        const y = yOfMidi(m) + rh * 0.06, hh = rh * 0.88;
        ctx.fillStyle = bg; ctx.fillRect(0, y, bw, hh);
      }
      ctx.strokeStyle = '#0c0a07'; ctx.lineWidth = dpr;
      ctx.beginPath(); ctx.moveTo(kw, 0); ctx.lineTo(kw, H); ctx.stroke();
      for (let m = m0; m <= m1; m++) if (m % 12 === 0) {
        const y = yOfMidi(m);
        ctx.fillStyle = '#7a5e26'; ctx.font = '600 ' + (9 * dpr) + 'px "Spline Sans Mono",monospace';
        ctx.fillText('C' + (m / 12 - 1), kw * 0.66, y + rh * 0.74);
      }
    }

    function drawGesture(n, x, y, w, h) {
      if (!n.art || n.art === 'pluck' || w < 8 * dpr) return;
      const mid = y + h / 2, a = x + 3 * dpr, b = x + w - 3 * dpr, amp = h * 0.24;
      ctx.save(); ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip();
      ctx.strokeStyle = '#5e2a33'; ctx.lineWidth = 1.6 * dpr; ctx.lineCap = 'round'; ctx.beginPath();
      if (n.art === 'vibrato') for (let q = a; q <= b; q += dpr) { const v = mid + Math.sin((q - a) / (2.1 * dpr)) * amp; q === a ? ctx.moveTo(q, v) : ctx.lineTo(q, v); }
      else if (n.art === 'slide') { const e = Math.min(b, a + 16 * dpr); ctx.moveTo(a, y + h * 0.8); ctx.lineTo(e, mid); ctx.lineTo(b, mid); }
      else if (n.art === 'legato') { ctx.moveTo(a, mid + amp); ctx.quadraticCurveTo((a + b) / 2, mid - 2.4 * amp, b, mid + amp); }
      else { ctx.moveTo(a, mid); ctx.lineTo(b, mid); }
      ctx.stroke();
      if (n.legato && n.art === 'vibrato') { ctx.beginPath(); ctx.moveTo(x + dpr, y); ctx.lineTo(x + dpr, y + h); ctx.lineWidth = 2.5 * dpr; ctx.stroke(); }
      ctx.restore();
    }

    function draw() {
      const W = cv.width, H = cv.height, kw = KEYW * dpr, rh = rowH();
      ctx.clearRect(0, 0, W, H);
      ctx.save(); ctx.beginPath(); ctx.rect(kw, 0, W - kw, H); ctx.clip();
      const m0 = Math.floor(viewLo) - 1, m1 = Math.ceil(topF()) + 1;
      for (let m = m0; m <= m1; m++) {                          // row background, black-key rows slightly darker
        const y = yOfMidi(m);
        ctx.fillStyle = isBlack(m) ? '#15130e' : '#1d1a14';
        ctx.fillRect(kw, y, W - kw, rh);
      }
      const bFrom = Math.floor(viewStart), bTo = Math.ceil(viewStart + viewLen);
      ctx.strokeStyle = 'rgba(176,141,79,.07)'; ctx.lineWidth = dpr;
      for (let b = bFrom; b <= bTo; b += SNAP) { if (b % 1 === 0) continue; const x = xOfBeat(b); ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
      for (let b = bFrom; b <= bTo; b++) {
        const x = xOfBeat(b), bar = ((((b % BPB) + BPB) % BPB) === 0);
        ctx.strokeStyle = bar ? 'rgba(176,141,79,.5)' : 'rgba(176,141,79,.18)';
        ctx.lineWidth = bar ? 1.3 * dpr : dpr;
        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
        if (bar && b >= 0) { ctx.fillStyle = '#b9a678'; ctx.font = (10 * dpr) + 'px "Spline Sans Mono",monospace'; ctx.fillText('' + (b / BPB + 1), x + 5 * dpr, 13 * dpr); }
      }
      for (let m = m0; m <= m1; m++) if (m % 12 === 0) {        // horizontal C reference lines
        const y = yOfMidi(m); ctx.strokeStyle = 'rgba(176,141,79,.12)'; ctx.lineWidth = dpr;
        ctx.beginPath(); ctx.moveTo(kw, y); ctx.lineTo(W, y); ctx.stroke();
      }
      notes.forEach(n => {
        if (n.start + n.len < viewStart || n.start > viewStart + viewLen || n.midi < viewLo - 1 || n.midi > topF() + 1) return;
        const x = xOfBeat(n.start), y = yOfMidi(n.midi), w = Math.max(2 * dpr, (n.len / viewLen) * gridX());
        const top = y + dpr, high = rh - 2 * dpr;
        ctx.fillStyle = velColor(n.vel); ctx.fillRect(x, top, Math.max(2 * dpr, w - dpr), high);
        // the note is timbre-coloured; a gesture chosen by hand is drawn on it in the behavior colour
        drawGesture(n, x, top, w - dpr, high);
      });
      if (recording === true && recHeadBeat >= 0) { const x = xOfBeat(recHeadBeat); ctx.strokeStyle = '#d9544e'; ctx.lineWidth = 1.5 * dpr; ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
      if (playing) { const x = xOfBeat(playBeat); ctx.strokeStyle = '#f0e6cc'; ctx.lineWidth = 1.5 * dpr; ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
      ctx.restore();
      drawKeyboard();
    }

    // ---- Editing ----
    function evPos(e) { const r = cv.getBoundingClientRect(); return { px: (e.clientX - r.left) * dpr, py: (e.clientY - r.top) * dpr }; }
    function hitNote(beat, midi) { return notes.find(n => n.midi === midi && beat >= n.start && beat <= n.start + n.len); }
    function nearEnd(n, px) { return Math.abs(px - xOfBeat(n.start + n.len)) < 7 * dpr; }
    cv.addEventListener('mousedown', e => {
      if (recording) return;
      const { px, py } = evPos(e);
      if (px < KEYW * dpr) return;
      const beat = beatOfX(px), midi = midiOfY(py);
      if (midi < PITCH_LO || midi > PITCH_HI || beat < 0) return;
      const hit = hitNote(beat, midi);
      if (hit) drag = nearEnd(hit, px) ? { mode: 'resize', n: hit } : { mode: 'move', n: hit, gb: beat - hit.start };
      else { const n = { midi, start: snap(beat), len: SNAP, vel: 100 }; notes.push(n); drag = { mode: 'resize', n }; if (api()) { window.pywebview.api.note_on(midi, 100); preview = midi; } }
      draw(); e.preventDefault();
    });
    window.addEventListener('mousemove', e => {
      if (!drag) return;
      const { px, py } = evPos(e);
      const beat = beatOfX(px), midi = clamp(midiOfY(py), PITCH_LO, PITCH_HI);
      if (drag.mode === 'resize') drag.n.len = Math.max(SNAP, snap(beat - drag.n.start));
      else { drag.n.start = Math.max(0, snap(beat - drag.gb)); if (midi !== drag.n.midi) { drag.n.midi = midi; if (api()) { window.pywebview.api.note_off(preview); window.pywebview.api.note_on(midi, drag.n.vel); preview = midi; } } }
      draw();
    });
    window.addEventListener('mouseup', () => { if (preview >= 0 && api()) window.pywebview.api.note_off(preview); preview = -1; if (drag) dirty(); drag = null; });
    cv.addEventListener('mousemove', e => {                     // hover cursor hint
      if (drag || recording) return;
      const { px, py } = evPos(e);
      if (px < KEYW * dpr) { cv.style.cursor = 'default'; return; }
      const hit = hitNote(beatOfX(px), midiOfY(py));
      cv.style.cursor = hit ? (nearEnd(hit, px) ? 'ew-resize' : 'move') : 'crosshair';
    });
    function delAt(e) { const { px, py } = evPos(e); const hit = hitNote(beatOfX(px), midiOfY(py)); if (hit) { notes = notes.filter(n => n !== hit); draw(); dirty(); } return !!hit; }
    cv.addEventListener('dblclick', delAt);

    // ---- Context menu: articulation label / delete ----
    let ctxMenu = null;
    function closeCtx() { if (ctxMenu) { ctxMenu.remove(); ctxMenu = null; } }
    function showArtMenu(e, note) {
      e.preventDefault(); closeCtx();
      const m = document.createElement('div');
      m.className = 'notemenu'; m.setAttribute('role', 'menu');
      const items = [
        { label: 'Let the behavior decide', art: 'pluck' },
        { label: 'Straight', art: 'straight' },
        { label: 'Vibrato', art: 'vibrato' },
        { label: 'Slide', art: 'slide' },
        { label: 'Strum', art: 'strum' },
        { label: 'Legato', art: 'legato' },
        { label: 'Legato and vibrato', art: 'vibrato', legato: true },
        { label: 'Delete note', action: 'del' },
      ];
      items.forEach(it => {
        const d = document.createElement('button');
        d.textContent = it.label; d.setAttribute('role', it.art ? 'menuitemradio' : 'menuitem');
        if (it.art) d.setAttribute('aria-checked', (note.art || 'pluck') === it.art && !!note.legato === !!it.legato);
        else d.className = 'del';
        d.onclick = () => {
          closeCtx();
          if (it.action === 'del') { notes = notes.filter(n => n !== note); }
          else {
            note.art = it.art;
            if (it.legato) note.legato = true;
            else delete note.legato;
          }
          draw(); dirty();
        };
        m.appendChild(d);
      });
      m.style.left = Math.min(e.clientX, window.innerWidth - 190) + 'px';
      m.style.top = Math.min(e.clientY, window.innerHeight - 240) + 'px';
      document.body.appendChild(m);
      ctxMenu = m;
    }
    window.addEventListener('mousedown', e => { if (ctxMenu && !ctxMenu.contains(e.target)) closeCtx(); });
    cv.addEventListener('contextmenu', e => {
      e.preventDefault();
      const { px, py } = evPos(e);
      const hit = hitNote(beatOfX(px), midiOfY(py));
      if (hit) showArtMenu(e, hit);
      else delAt(e);
    });
    cv.addEventListener('wheel', e => {                         // wheel: vertical pitch; Shift or horizontal scroll: time
      if (recording) return;
      const horiz = e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY);
      if (horiz) { const d = (e.deltaX || e.deltaY) / 45; viewStartTarget = clamp(viewStartTarget + d, 0, Math.max(0, timelineBeats() - viewLen * 0.5)); }
      else { viewLoTarget = clamp(viewLoTarget - e.deltaY / 40, PITCH_LO, maxViewLo()); }
      kick(); e.preventDefault();
    }, { passive: false });

    // ---- Playback options and metronome ----
    let metroOn = false, countinOn = false, loopOn = false;   // loop: restart from the beginning at the end
    let neuralInst = 'tone:__default__';              // the page's starting pair (Synth Pad), so the first Play matches the label; '' = off, else a name from list_instruments
    let instruments = ['violin', 'trumpet', 'guitar', 'glass'];   // default order before the backend returns its list
    const liveTone = document.getElementById('prLiveTone');
    const snapRecording = document.getElementById('prSnapRecording');
    if (snapRecording) {
      snapRecording.checked = false;
      snapRecording.onchange = () => dirty();
    }
    const performanceMenu = document.getElementById('prPerformance');
    const dynamicsMenu = document.getElementById('prDynamics');
    const loadReference = document.getElementById('prReferenceNotes');
    const performanceMode = () => performanceMenu ? performanceMenu.value : 'classic';
    const dynamicsMode = () => dynamicsMenu ? dynamicsMenu.value : 'blend';
    let behaviorSrc = '';
    function syncPerformance() {
      // Your keys has no recorded gesture library. Never let Classic substitute one.
      if (liveTone) {
        liveTone.disabled = !behaviorSrc;
        if (!behaviorSrc) liveTone.checked = true;
      }
      if (!performanceMenu) return;
      performanceMenu.disabled = !behaviorSrc;
      const mode = performanceMode();
      const live = liveTone && liveTone.checked;
      document.getElementById('prDynamicsLabel').hidden = live || mode === 'classic';
      loadReference.hidden = live || mode !== 'reference';
      document.getElementById('prPerformanceHint').textContent = !behaviorSrc ? 'Select a behavior to use phrase modes.' : live ? (neuralInst.startsWith('tone:') ? 'Written gestures uses note markings. Choose Classic or Phrase for the behavior library.' : 'Live timbre uses the keyboard sound.') :
        mode === 'reference' ? 'Add a WAV file, then match one note to each detected note.' :
        mode === 'phrase' ? 'Retrieves gestures in sequence and keeps the MIDI timing.' : '';
    }
    if (liveTone) liveTone.onchange = () => { syncPerformance(); window.quillRouteChanged?.(liveTone.checked); dirty(); };
    if (performanceMenu) performanceMenu.onchange = () => {
      if (liveTone) { liveTone.checked = false; window.quillRouteChanged?.(false); }
      if (dynamicsMenu) dynamicsMenu.value = performanceMode() === 'reference' ? 'source' : 'blend';
      syncPerformance();
      dirty();
    };
    if (dynamicsMenu) dynamicsMenu.onchange = dirty;
    syncPerformance();
    const trainedLive = () => liveTone && liveTone.checked && neuralInst &&
      !neuralInst.startsWith('tone:') && !!document.getElementById('trainedSound')?.checked;
    const neuralMode = () => !!neuralInst && (!(liveTone && liveTone.checked) || trainedLive());
    const neuralOpts = () => ({ behavior: behaviorSrc || null, traj_gain: trajGain, vibrato_source: vibSource,
      randomness: vibRandom, performance: trainedLive()?'keys':performanceMode(), dynamics: dynamicsMode() });
    let trajGain = 1.0;                               // trajectory strength 0.3–2.0
    let vibSource = 'retrieval';                      // 'retrieval' / 'model'
    let vibRandom = 0.3;                              // vibrato randomness 0–1
    let _ac = null, _schedTimer = null, _nextClick = 0, _clickBeat = 0;
    function getAC() { if (!_ac) { try { _ac = new (window.AudioContext || window.webkitAudioContext)(); } catch (e) { return null; } } if (_ac.state === 'suspended') _ac.resume(); return _ac; }
    function tick(accent, when) {
      const ac = getAC(); if (!ac) return;
      const o = ac.createOscillator(), g = ac.createGain();
      o.frequency.value = accent ? 2000 : 1250;
      g.gain.setValueAtTime(0.0001, when); g.gain.exponentialRampToValueAtTime(accent ? 0.5 : 0.3, when + 0.001); g.gain.exponentialRampToValueAtTime(0.0001, when + 0.045);
      o.connect(g).connect(ac.destination); o.start(when); o.stop(when + 0.05);
    }
    function _sched() { const ac = getAC(); if (!ac) return; const bd = 60 / bpm; while (_nextClick < ac.currentTime + 0.12) { tick((((_clickBeat % BPB) + BPB) % BPB) === 0, _nextClick); _nextClick += bd; _clickBeat++; } _schedTimer = setTimeout(_sched, 25); }
    function startMetro(fromBeat) {
      if (api() && window.pywebview.api.click_on) { window.pywebview.api.click_on(bpm, BPB, nextTake()); return; }   // sample-accurate engine click
      const ac = getAC(); if (!ac) return; stopMetro(); _clickBeat = fromBeat || 0; _nextClick = ac.currentTime + 0.06; _sched();   // browser fallback: WebAudio
    }
    function stopMetro() {
      if (api() && window.pywebview.api.click_off) window.pywebview.api.click_off(nextTake());
      if (_schedTimer) clearTimeout(_schedTimer); _schedTimer = null;
    }

    // Keep the exact dry bus independent of the editable score. Existing takes
    // without a performance file, edits and imported scores use the usual render.
    let original = null, originalEnd = 0;
    const signature = () => JSON.stringify([bpm, neuralInst, behaviorSrc, liveTone?.checked,
      neuralOpts(), window.quillTakeSettings?.(), (previous || notes).map(toSeconds)]);
    const matches = () => original && original.key === signature();
    const recordedId = () => original?.enabled && matches() ? original.id : null;
    function savedPerformance() {
      if (!original) return {};
      // A re-render must never orphan the last recording.
      return matches() ? {original_id:original.id, recorded_id:original.id, use_original:original.enabled}
                       : {original_id:original.id, use_original:false};
    }
    function syncOriginal() {
      const button = document.getElementById('prOriginal');
      if (!button) return;
      button.hidden = !original || !!recording || !!finishing;
      if (button.hidden) return;
      button.disabled = playing;
      const active = !!recordedId();
      button.textContent = active ? 'Original take' : 'Play notes';
      button.setAttribute('aria-pressed', String(active));
      button.title = active
        ? 'Play and export the recorded performance. Click to render the notes instead.'
        : 'Rendering the editable notes. Click to use the original performance.';
      button.onclick = () => { original.enabled = !active; original.key = signature(); syncOriginal(); dirty(true); };
    }
    // Never race a dragged Studio control against a snapshot taken by Python.
    // With no writes pending, preserve the synchronous transport path.
    function afterControls(action) {
      const pending=window.quillControlPending?.();
      return pending ? pending.then(action) : action();
    }
    // ---- Recording ----
    let finishing = null, arming = null, previous = null, takeId = 0;
    function abandonTake(id) {
      if (id !== takeId || !previous) return;
      notes = previous; previous = null; recording = false; recHeadBeat = -1;
      stopMetro(); syncRecBtn(); kick();
      window.quillToast?.('Recording failed. The previous notes were kept.', 'err');
    }
    function recStart() {
      if (finishing) return;
      if (!api()) return;
      const id = ++takeId;
      previous = notes;
      notes = []; viewStart = 0; viewStartTarget = 0; recHeadBeat = 0;
      const bd = 60 / bpm;
      const arm = () => {
        recording = true; recT0 = performance.now();
        try {
          const start = afterControls(() => api().begin_performance && api().finish_performance
            ? api().begin_performance() : api().record_start());
          if (start === false) return abandonTake(id);
          arming = start?.then ? start.then(ok => {
            if (ok === false) throw new Error('Record not armed');
            pollRec(id);
            return true;
          }).catch(() => { abandonTake(id); return false; }) : null;
          if (!arming) pollRec(id);
          kick();
        } catch (_) { abandonTake(id); }
      };
      if (countinOn) { recording = 'lead'; startMetro(-BPB); kick(); setTimeout(() => { if (id !== takeId || recording !== 'lead') return; if (!metroOn) stopMetro(); arm(); }, BPB * bd * 1000); }
      else { if (metroOn) startMetro(0); arm(); }
    }
    function pollRec(id) {
      if (id !== takeId || recording !== true) return;
      window.pywebview.api.record_poll().then(res => {
        if (id !== takeId || recording !== true) return;
        const bd = 60 / bpm;
        notes = (res.notes || []).map(n => ({ midi: n.midi, start: n.start / bd, len: Math.max(0.1, n.len / bd), vel: n.vel, ...articulationOf(n) }));
        setTimeout(() => pollRec(id), 55);
      }).catch(() => { if (recording === true) setTimeout(() => pollRec(id), 120); });
    }
    function recStop() {
      const wasLead = (recording === 'lead');
      recording = false; recHeadBeat = -1; stopMetro();
      if (!api() || wasLead) { notes = previous || []; previous = null; draw(); return; }
      const id = takeId, bd = 60 / bpm, grid = snapRecording?.checked === true;
      const stopRequest = () => api().begin_performance && api().finish_performance
        ? api().finish_performance() : api().record_stop();
      // The bridge dispatches arm and stop on separate threads.
      const request = arming ? arming.then(ok => ok ? stopRequest() : null) : stopRequest();
      finishing = request.then(result => {
        const rec = Array.isArray(result) ? result : result?.notes;
        if (!Array.isArray(rec)) return abandonTake(id);
        if (!rec.length && previous?.length) {
          notes = previous; previous = null; kick();
          window.quillToast?.('No notes received. Previous take kept.');
          return;
        }
        notes = rec.map(n => {
          const start = grid ? snap(n.start / bd) : n.start / bd;
          const end = grid ? snap((n.start + n.len) / bd) : (n.start + n.len) / bd;
          return { midi: n.midi, start, len: grid ? Math.max(SNAP, end - start) : n.len / bd,
                   vel: n.vel || 100, ...articulationOf(n) };
        });
        previous = null;
        original = result.id && !grid ? {id:result.id, key:signature(), enabled:true} : null;
        if (result.warning) window.quillToast?.(result.warning, 'err');
        viewStartTarget = 0; centerOnNotes(); kick(); dirty(true);
      }).catch(() => abandonTake(id)).finally(() => { arming = finishing = null; });
    }

    // ---- Playback ----
    // Play and Stop reach Python on separate threads. The number tells it which came last.
    let takeNo = 0;
    const nextTake = () => (takeNo = Math.max(takeNo + 1, Date.now()));
    function play() {
      if (recording) return stopAll();
      if (finishing) return;
      stop(); if (!notes.length && !recordedId()) return;
      playing = true; playBeat = 0; viewStart = 0; viewStartTarget = 0;
      const bd = 60 / bpm; t0 = performance.now();
      const id = recordedId();
      if (id && api()?.play_performance) {
        const stamp = t0;
        renderWait = true;
        const failed = msg => {
          if (!playing || stamp !== t0) return;
          stop(); window.quillToast?.(msg || 'Original take unavailable. Switch to Play notes.', 'err');
        };
        api().play_performance(id, nextTake()).then(r => {
          if (!playing || stamp !== t0) return;
          if (!r?.ok) return failed(r?.msg);
          originalEnd = r.dur / bd;
          t0 = performance.now(); renderWait = false;
        }).catch(() => failed());
        kick(); return;
      }
      if (neuralMode() && api() && window.pywebview.api.play_notes_neural) {  // DDSP or a captured Instant tone with a behavior
        // The call returns once the render is done and the audio has been handed to the output. Starting the playhead
        // at the click made it run ahead of the sound by the render time (a few seconds on a timbre's first use).
        renderWait = true; const myT0 = t0;
        const stamp = nextTake(), inst = neuralInst;
        const p = afterControls(() => {
          if(!playing || myT0!==t0 || stamp!==takeNo || inst!==neuralInst) return {ok:false,msg:'Playback changed'};
          return window.pywebview.api.play_notes_neural(
          window.quillPiano.getNotes(), bpm, neuralInst,
          behaviorSrc || null, trajGain, vibSource, vibRandom, null, null, trainedLive()?'keys':performanceMode(), dynamicsMode(), stamp);
        });
        // A failed render (missing checkpoint, no torch, missing tone file) must not pass for a silent take.
        if (p && p.then) p.then(r => {
          if (!playing || t0 !== myT0) return;                              // stopped or restarted while rendering
          if (r && r.ok === false) { if (window.quillToast) window.quillToast(r.msg || 'Render failed', 'err'); stop(); return; }
          t0 = performance.now(); renderWait = false;
        }).catch(() => {
          if (playing && t0 === myT0) { window.quillToast?.('Render failed', 'err'); stop(); }
        });
        else renderWait = false;
      } else if (api() && window.pywebview.api.play_notes) {               // hand the whole thing to sample-accurate engine scheduling, notes and click share a clock
        window.pywebview.api.play_notes(window.quillPiano.getNotes(), bpm, metroOn, BPB, nextTake());
      } else {                                                             // browser fallback: setTimeout triggers each note
        if (metroOn) startMetro(0);
        const seq = notes.slice().sort((a, b) => a.start - b.start);
        seq.forEach((n, i) => {
          const prev = i > 0 ? seq[i - 1].midi : -1;
          timers.push(setTimeout(() => api() && window.pywebview.api.note_on(n.midi, n.vel, n.art || 'pluck', prev), n.start * bd * 1000));
          timers.push(setTimeout(() => api() && window.pywebview.api.note_off(n.midi), (n.start + n.len) * bd * 1000));
        });
      }
      kick();
    }
    function stop() {
      playing = false; originalEnd = 0; renderWait = false; timers.forEach(clearTimeout); timers = [];
      stopMetro();
      if (api() && window.pywebview.api.stop_playback) window.pywebview.api.stop_playback(nextTake());   // cancel the engine plan + release notes
      else if (api()) notes.forEach(n => window.pywebview.api.note_off(n.midi));
      kick();
    }

    // ---- Toolbar and external interface ----
    const byId = id => document.getElementById(id);
    function syncRecBtn() { const b = byId('prRec'); if (b) b.style.color = recording ? '#d9544e' : ''; }
    function toggleRec() { recording ? recStop() : recStart(); syncRecBtn(); }
    function stopAll() { if (recording) { recStop(); syncRecBtn(); } stop(); }
    if (byId('prRec')) byId('prRec').onclick = toggleRec;
    if (byId('prPlay')) byId('prPlay').onclick = play;
    if (byId('prStop')) byId('prStop').onclick = stopAll;
    if (byId('prClear')) byId('prClear').onclick = () => { stop(); notes = []; viewStartTarget = 0; centerOnNotes(); kick(); dirty(); };
    // One native save dialog at a time, including the wait for control updates.
    // A late feedback timer belongs only to the click that created it.
    let exporting = false;
    const feedback = new WeakMap();
    async function exportTake(fmt, btn) {
      if (exporting || recording || finishing || !api() || !window.pywebview.api.export_take) return;
      const job = {label: feedback.get(btn)?.label ?? btn.textContent};
      feedback.set(btn, job);
      exporting = true;
      btn.textContent = '…';
      try {
        const id = recordedId();
        const options = id ? {recorded_id:id} : neuralMode() ? neuralOpts() : null;
        const score = window.quillPiano.getNotes(), tempo = bpm, source = neuralInst;
        const result = await afterControls(() => source !== neuralInst
          ? {ok:false, msg:'Timbre changed. Export again.'}
          : window.pywebview.api.export_take(score, tempo, fmt, options));
        if (result?.msg === 'cancelled') {
          btn.textContent = job.label;
          return;
        }
        if (!result?.ok) window.quillToast?.(result?.msg || 'Export failed.', 'err');
        btn.textContent = result?.ok ? 'Saved' : 'Failed';
        setTimeout(() => {
          if (feedback.get(btn) === job) btn.textContent = job.label;
        }, 1600);
      } catch {
        btn.textContent = job.label;
        window.quillToast?.('Export failed. Check the destination and try again.', 'err');
      } finally {
        exporting = false;
      }
    }
    if (byId('prOpen')) byId('prOpen').onclick = () => window.pywebview.api.choose_midi();
    if (loadReference) loadReference.onclick = async () => {
      const source = behaviorSrc;
      try {
        const result = await window.pywebview.api.reference_notes(source);
        if (source !== behaviorSrc || performanceMode() !== 'reference') return;
        if (!result.ok) return window.quillToast(result.msg, 'err');
        if (result.notes.some(n => n.midi < PITCH_LO || n.midi > PITCH_HI))
          return window.quillToast('Reference contains pitches outside A0–C8.', 'err');
        window.quillApplyMidi({notes: result.notes, input: result.notes.length}, source);
      } catch (err) { window.quillToast('Unable to load reference notes.', 'err'); }
    };
    window.quillApplyMidi = (score, name) => {
      const incoming = score.notes.filter(n => n.midi >= PITCH_LO && n.midi <= PITCH_HI);
      if (!incoming.length || recording || finishing) {
        window.quillToast(recording || finishing ? 'Stop recording before opening MIDI.' : 'No notes in the piano roll range (A0–C8).', 'err');
        return;
      }
      if (notes.length && !window.confirm('Replace the notes in the piano roll with ' + name + '?')) return;
      window.quillPiano.setNotes(incoming);
      dirty();
      const summary = [name + ' · ' + incoming.length + '/' + score.input + ' notes'];
      if (score.input > score.notes.length) summary.push('Single melody only. Extra voices omitted.');
      if (score.trimmed) summary.push(score.trimmed + ' overlaps trimmed');
      if (incoming.length < score.notes.length) summary.push('out-of-range notes omitted');
      window.quillToast(summary.concat(score.warnings || []).join(' · '));
    };
    if (byId('prMidi')) byId('prMidi').onclick = () => exportTake('midi', byId('prMidi'));
    if (byId('prWav')) byId('prWav').onclick = () => exportTake(neuralMode() ? 'wav_neural:' + neuralInst : 'wav', byId('prWav'));
    // called after the backend saves a timbre or finishes a bake
    window.quillRefreshInstruments = () => {
      if (api() && window.pywebview.api.list_instruments)
        window.pywebview.api.list_instruments().then(l => {
          if (l && l.length) instruments = l;
          if (neuralInst && neuralInst !== '' && instruments.indexOf(neuralInst) < 0) { neuralInst = ''; }
        }).catch(() => {});
    };
    // The workspace reads the library on startup and after a successful import.
    if (byId('prImport')) {
      byId('prImport').onclick = () => {
        if (!api() || !window.pywebview.api.import_style_wav) return;
        const btn = byId('prImport'), orig = btn.textContent;
        btn.textContent = '…';
        window.pywebview.api.import_style_wav().then(r => {
          if (r && r.ok) {
            btn.textContent = 'Added ' + r.name;
            behaviorSrc = r.name;
            if (window.quillPickBehavior) window.quillPickBehavior(r.name);
            window.quillBehaviorsChanged?.();
            if (window.quillToast) window.quillToast(r.name + ' · ' + r.n_notes + ' notes');
            dirty();
          } else {
            btn.textContent = (r && r.msg && r.msg !== 'cancelled') ? 'Failed' : orig;
            if (r && r.msg && r.msg !== 'cancelled' && window.quillToast) window.quillToast(r.msg, 'err');
          }
          setTimeout(() => { btn.textContent = orig; }, 2000);
        }).catch(() => { btn.textContent = orig; });
      };
    }

    window.quillPiano = {
      syncOriginal,
      usingOriginal: () => !!recordedId(),
      route: () => recordedId() ? 'Original take' : trainedLive() ? 'Live keys' :
        neuralMode() ? performanceMode() : 'Written gestures',
      useBehavior: () => {
        if (!behaviorSrc || !liveTone || !performanceMenu || recording || finishing || playing) return;
        liveTone.checked = false;
        performanceMenu.value = 'classic';
        if (original) original.enabled = false;
        syncPerformance();
        window.quillRouteChanged?.(false);
        dirty(true);
      },
      restorePerformance: async st => {
        const token = st?.original_id || st?.recorded_id;
        if (!token || !api()?.performance_exists) return;
        if (await api().performance_exists(token)) {
          original = {id:token, enabled:st.use_original === true, key:signature()};
          syncOriginal();
        } else window.quillToast?.('Original recording missing. Restored the editable notes.', 'err');
      },
      transportState: () => ({playing, recording, finishing: !!finishing, renderWait, seconds: (recording ? recHeadBeat : playBeat) * 60 / bpm, loopOn}),
      getNotes: () => notes.map(toSeconds),
      setBPM: b => { bpm = +b || 120; draw(); },
      // convert notes in seconds to beats; used for session restore and loading example phrases
      setNotes: (list) => {
        stop(); if (original) original.enabled = false; const bd = 60 / bpm;
        notes = (list || []).filter(n => n && isFinite(+n.midi) && +n.midi >= PITCH_LO && +n.midi <= PITCH_HI && isFinite(+n.start) && +n.len > 0)
          .map(n => ({ midi: Math.round(+n.midi), start: Math.max(0, +n.start / bd), len: +n.len / bd, vel: clamp(Math.round(+n.vel || 100), 1, 127), ...articulationOf(n) }));
        viewStartTarget = 0; centerOnNotes(); kick();
      },
      // draw now at the target view, without waiting for animation frames (the page calls this while the window is covered)
      redraw: () => { if (!playing && recording !== true) { viewStart = viewStartTarget; viewLo = viewLoTarget; } draw(); },
      syncPerformance,
      resetPerformance: () => {
        if (performanceMenu) performanceMenu.value = 'classic';
        if (dynamicsMenu) dynamicsMenu.value = 'blend';
        syncPerformance();
      },
      getState: () => ({ bpm, notes: (previous || notes).map(toSeconds),
        ...savedPerformance(), snap_recording: snapRecording?.checked === true, live_timbre: !!liveTone?.checked, neural: neuralInst, behavior: behaviorSrc,
        traj_gain: trajGain, vib_source: vibSource, vib_random: vibRandom,
        performance: performanceMode(), dynamics: dynamicsMode() }),
      // session restore. Order: BPM first, then notes (beats depend on BPM), options last
      applyState: (st) => {
        if (!st) return;
        if (st.bpm) { bpm = clamp(+st.bpm, 40, 240); }
        if (Array.isArray(st.notes)) window.quillPiano.setNotes(st.notes);
        if (typeof st.neural === 'string') { neuralInst = (st.neural && instruments.indexOf(st.neural) >= 0) ? st.neural : (st.neural || ''); }
        if (typeof st.behavior === 'string') { behaviorSrc = st.behavior; }
        if (snapRecording) snapRecording.checked = st.snap_recording === true;
        if (liveTone && typeof st.live_timbre === 'boolean') liveTone.checked = st.live_timbre;
        if (performanceMenu) performanceMenu.value = st.performance || 'classic';
        if (dynamicsMenu) dynamicsMenu.value = st.dynamics || 'blend';
        syncPerformance();
        if (st.traj_gain != null) window.quillPiano.setTrajGain(st.traj_gain);
        if (st.vib_source) { vibSource = st.vib_source === 'model' ? 'model' : 'retrieval'; }
        if (st.vib_random != null) { vibRandom = clamp(+st.vib_random, 0, 1); }
        draw();
      },
      clear: () => { stop(); notes = []; viewStartTarget = 0; centerOnNotes(); kick(); },
      finishRecording: () => { if (recording) stopAll(); return finishing; },
      record: toggleRec, play: play, stop: stopAll, isRecording: () => recording,
      isExporting: () => exporting,
      setMetro: v => { metroOn = !!v; if (!metroOn && !recording && !playing) stopMetro(); },
      setLoop: v => { loopOn = !!v; },
      setCountin: v => { countinOn = !!v; },
      setTimeSig: n => { BPB = Math.max(2, Math.min(12, +n || 4)); draw(); },
      setNeural: v => { neuralInst = (v === true ? 'violin' : v || ''); },
      setBehavior: v => { behaviorSrc = v || ''; syncPerformance(); },
      setTrajGain: v => { trajGain = Math.max(0.3, Math.min(2.0, +v || 1.0)); }
    };

    window.addEventListener('pywebviewready', () => window.quillRefreshInstruments?.());
    window.addEventListener('resize', fit);
    if (window.ResizeObserver) new ResizeObserver(fit).observe(cv);
    fit();
    setTimeout(fit, 250); setTimeout(fit, 800); setTimeout(fit, 1600);
    return true;
  }
  function sized() { const cv = document.getElementById('prCanvas'); if (!cv) return false; const r = cv.getBoundingClientRect(); return r.width > 4 && r.height > 4; }
  let tries = 0;
  const iv = setInterval(() => { if ((sized() && init()) || ++tries > 150) clearInterval(iv); }, 80);
})();
