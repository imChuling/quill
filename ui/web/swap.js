// Each column supplies the behavior. Neither the source files nor the MIDI notes change.
window.mountQuillSwap = function (app) {
  const trigger = document.getElementById('quillSwap');
  if (!trigger) return;
  const box = document.createElement('section');
  box.id = 'swapPanel';
  box.hidden = true;
  box.setAttribute('aria-label', 'Advanced');
  box.innerHTML = `
    <header><strong>Advanced</strong><button type="button" class="btn quiet">Close</button></header>
    <h2>Compare two recordings</h2>
    <div class="sources"><label>A <select aria-label="Recording A"></select></label>
      <label>B <select aria-label="Recording B"></select></label></div>
    <div class="matrix"></div>
    <p aria-live="polite"></p>
    <h2>Model</h2>
    <label class="modelOption"><input type="checkbox" id="trainedSound" checked> Original DDSP · keys &amp; Classic render</label>
    <div id="resonanceRow" hidden><label class="modelOption" title="Uncheck to compare the 0.12 sound with the same performance. Applies to keys and Live timbre."><input type="checkbox" id="capturedResonance" checked> Captured resonance · keys &amp; Live timbre</label></div>
    <div id="detailRow" hidden><label class="modelOption" title="Follow the recorded attack and connection of each note. Uncheck for 0.13. Applies to Solo keys and Live timbre."><input type="checkbox" id="phraseDetail" checked> Attack &amp; phrasing · Follow take</label></div>
    <div id="noiseRow" hidden>
      <label class="modelOption" title="Native keys and Live timbre. Both new modes guard low notes. Classic is unchanged.">Noise
        <select id="toneNoise">
          <option value="clean">Clean · less rumble and hiss</option>
          <option value="balanced" selected>Balanced · keep texture</option>
          <option value="original" title="Version 0.14">Original</option>
        </select>
      </label>
    </div>
    <div id="registerRow" hidden><label class="modelOption" title="Follow this recording’s harmonic balance across pitches. Uncheck for the 0.17 response."><input type="checkbox" id="registerShape" checked> Register model</label></div>
    <div id="contrastRow" hidden><label class="modelOption" title="Respond to touch, changes in drive and gesture using this recording’s harmonic contrasts. Uncheck for 0.27. Version 0.28."><input type="checkbox" id="contrastTone" checked> Dynamic contrast</label></div>
    <div id="continuousRow" hidden><label class="modelOption" title="Use the receiver’s learned response to touch, note age and gesture across registers. Uncheck for 0.26. Version 0.27."><input type="checkbox" id="continuousTone" checked> Continuous response</label></div>
    <div id="spanRow" hidden><label class="modelOption" title="Estimate harmonic colour on unrecorded keys from this timbre. Uncheck to return to 0.25. Version 0.26."><input type="checkbox" id="spanTone" checked> Unrecorded keys</label></div>
    <div id="acousticRow" hidden><label class="modelOption" title="Follow the captured instrument’s partial balance as pitch, touch and note age change. Uncheck for the previous tone. Version 0.25."><input type="checkbox" id="acousticTone" checked> Acoustic response</label></div>
    <div id="dynamicRow" hidden><label class="modelOption" title="Use this instrument’s learned response to attack, level and velocity. Uncheck for 0.18."><input type="checkbox" id="dynamicTone" checked> Dynamic timbre</label></div>
    <div id="couplingRow" hidden><label class="modelOption" title="Follow relative brightness and texture on Native captures. Uncheck to disable this layer. Requires Solo, Expressive keys and Follow take."><input type="checkbox" id="gestureColour" checked> Gesture colour · Follow take</label></div>
    <div id="modelHint"></div>
    <details><summary>Research layers</summary>
    <label class="modelOption" title="Experimental. Use the target model’s calibrated response and a separate level contour for expressive DDSP keys and Live timbre. Uncheck for 0.61. Version 0.62."><input type="checkbox" id="protectTimbre"> Preserve timbre</label>
    <label class="modelOption" title="For new Auto DDSP captures with measured harmonics. Use Solo, Follow take and Phrase · Separate notes and gestures for learned sustain. Version 0.63."><input type="checkbox" id="captureResponse"> Capture response <small id="captureStatus"></small></label>
    <label class="modelOption" title="Follow the captured vibrato, glide and pressure as keys are held. Combine with Transfer note connections for detached attacks. Version 0.65."><input type="checkbox" id="heldBehavior"> Develop held notes <small id="heldStatus"></small></label>
    <label class="modelOption" title="Coordinate strength and harmonic motion across held notes. Requires Action choice. Version 0.70."><input type="checkbox" id="sequenceBehavior"> Continuous gestures <small id="sequenceStatus"></small></label>
    <label class="modelOption" title="Adapt developing gestures to the active receiver after the attack. Requires Continuous gestures. Version 0.71."><input type="checkbox" id="responseControl"> Receiver calibration <small id="responseControlStatus"></small></label>
    <label class="modelOption" title="Requires Within-note motion and Native expressive keys. Version 0.76."><input type="checkbox" id="contextControl"> Context & sustain <small id="contextStatus"></small></label>
    <label class="modelOption" title="Requires Context &amp; sustain and Native expressive keys. Version 0.77."><input type="checkbox" id="breathControl"> Breath & motion <small id="breathStatus"></small></label>
    <label class="modelOption" title="Requires Breath &amp; motion and Native expressive keys. Version 0.78."><input type="checkbox" id="targetControl"> Target response <small id="targetStatus"></small></label>
    <label class="modelOption" title="Requires Target response and Native expressive keys. Version 0.79."><input type="checkbox" id="positionControl"> Entry & dynamics <small id="positionStatus"></small></label>
    <label class="modelOption" title="Requires Entry & dynamics and Native expressive keys. Version 0.80."><input type="checkbox" id="structureControl"> Excitation <small id="structureStatus"></small></label>
    <label class="modelOption" title="Use Develop held notes, Breath & motion and Native Solo. Version 0.81."><input type="checkbox" id="tech81Control"> Vibrato · Slide · Legato <small id="tech81Status"></small></label>
    <label class="modelOption" title="Requires 0.81 gestures and automatic Solo. Version 0.82."><input type="checkbox" id="decisionControl"> Context decisions <small id="decisionStatus"></small></label>
    <label class="modelOption" title="Requires automatic Solo, 0.81 and 0.82. Version 0.83."><input type="checkbox" id="profileControl"> Take profile <small id="profileStatus"></small></label>
    <label class="modelOption" title="Use measured vibrato cycles and connected pitch transitions. Version 0.86."><input type="checkbox" id="trajectory86Control"> Technique trajectories <small id="trajectory86Status"></small></label>
    <label class="modelOption" title="Check pitch transitions and schedule observed gestures from this take. Version 0.87."><input type="checkbox" id="evidence87Control"> Technique evidence <small id="evidence87Status"></small></label>
    <label class="modelOption" title="Schedule connected slides and delayed vibrato from the selected take. Version 0.88."><input type="checkbox" id="sequence88Control"> Action timing <small id="sequence88Status"></small></label>
    <label class="modelOption" title="Learn onset, sustain and withdrawal from a capture. Version 0.85."><input type="checkbox" id="phrase85Control"> Phrase dynamics <small id="phrase85Status"></small></label>
    <label class="modelOption" title="Native Solo with Take profile. Version 0.84."><input type="checkbox" id="touchControl"> Articulation response <small id="touchStatus"></small></label>
    <label class="modelOption" title="Requires Sustained excitation and Native expressive keys. Version 0.75."><input type="checkbox" id="flowControl"> Within-note motion <small id="flowStatus"></small></label>
    <label class="modelOption" title="Requires Modal attack and Native expressive keys. Version 0.74."><input type="checkbox" id="supportControl"> Sustained excitation <small id="supportStatus"></small></label>
    <label class="modelOption" title="Use only inharmonic resonances measured during Native capture. Version 0.73."><input type="checkbox" id="modalControl"> Modal attack <small id="modalStatus"></small></label>
    <label class="modelOption" title="Use the active tone’s register and touch response. Requires Receiver calibration. Version 0.72."><input type="checkbox" id="nonlinearControl"> Nonlinear response <small id="nonlinearStatus"></small></label>
    <label class="modelOption" title="Use recorded trajectories with stable pitch centres and causal timing evidence. Requires Energy motion. Version 0.69."><input type="checkbox" id="choiceBehavior"> Action choice <small id="choiceStatus"></small></label>
    <label class="modelOption" title="Independent relative energy and harmonic motion on Solo sustained notes, with Continuous paths. Version 0.68."><input type="checkbox" id="energyBehavior"> Energy motion <small id="energyStatus"></small></label>
    <label class="modelOption" title="Keep measured pitch and level motion within a key. Requires Gesture response and Capture response. Version 0.67."><input type="checkbox" id="motionBehavior"> Continuous paths <small id="motionStatus"></small></label>
    <label class="modelOption" title="Use supported pitch cycles and the receiving timbre’s measured response. Requires Develop held notes. Enable Capture response for dynamics. Version 0.66."><input type="checkbox" id="resonantBehavior"> Gesture response <small id="resonantStatus"></small></label>
    <label class="modelOption" title="Solo · Follow take · Learned behavior · Contextual joins · Separate notes and gestures. Needs six measured transitions in a sustained Capture. Preserves slides. Version 0.64."><input type="checkbox" id="portableBehavior"> Transfer note connections <small id="portableStatus"></small></label>
    </details>
    <h2>Following the recording</h2>
    <div class="phrase">
      <label><input type="checkbox" id="followTake"> Follow take</label>
      <button type="button" id="restartTake">Restart</button>
      <label style="grid-column:1/-1" title="Use your recent notes to adapt gestures. Uncheck for recorded order.">
        <input type="checkbox" id="learnedBehavior"> Learned behavior · new melodies
      </label>
      <label id="articulationRow" style="grid-column:1/-1" title="Learn relative separation from this take. Play overlapping keys in Solo. Switch off to compare with 0.28. Version 0.29.">
        <input type="checkbox" id="articulation"> Contextual joins
      </label>
      <div id="techniqueRow" style="grid-column:1/-1">
        <label>Solo techniques
          <select id="techniqueMode">
            <option value="off" title="Version 0.29">Off</option>
            <optgroup label="Local excitation">
              <option value="label_factor61">Phrase · Separate notes and gestures</option>
              <option value="label_intent60">Phrase · Follow MIDI melody</option>
              <option value="label_grace60">Phrase · Allow intermediate notes</option>
              <option value="label_shape59">Phrase · Gesture timing and shape</option>
              <option value="label_course">Phrase · Continuous actions</option>
              <option value="label_residual">Phrase · Recording signature</option>
              <option value="label_residual_context">Experiment · Context residual</option>
              <option value="label_stable">Phrase · Stable transitions</option>
              <option value="label_contour56">Experiment · Learned entry</option>
              <option value="label_evolution">Phrase · Evolving vibrato</option>
              <option value="label_context">Phrase · Learned accents</option>
              <option value="label_chain">Phrase · Connected accents</option>
              <option value="label_sequence">Phrase · Connected motion</option>
              <option value="label_gesture">Phrase · Gesture timing</option>
              <option value="label_unified">Phrase · Unified excitation</option>
              <option value="label_articulation">Phrase · Articulation</option>
              <option value="label_continuous">Phrase · Continuous actions</option>
              <option value="label_fidelity">Phrase · Gesture fidelity</option>
              <option value="label_response">Phrase · Instrument response</option>
              <option value="label_identity">Phrase · Timbre identity</option>
              <option value="label_motion">Phrase · Continuous gesture</option>
              <option value="label_evidence">Phrase · Recorded motion</option>
              <option value="label_arc">Phrase · Continuous</option>
              <option value="label_transfer">Transfer · New melody</option>
              <option value="label_palette">Transfer · Take distribution</option>
              <option value="label_contour">Continuity · Phrase + hold</option>
              <option value="label_track">Linked · Follow context</option>
              <option value="label_lift">Linked · Release</option>
              <option value="label_link">Linked · Hold detail</option>
              <option value="label_order">Linked · In order</option>
              <option value="label_flow">Flow · Motion + DDSP</option>
              <option value="label_path">Flow · Envelope only</option>
              <option value="label_mixed">Mixed · Auto</option>
              <option value="label_events" title="Version 0.36">Mixed · Earlier response</option>
              <option value="label_sustain">Hold · sustained</option>
              <option value="label_pulsed">Rearticulate · pulsed</option>
              <option value="label_impact">Strike · free decay</option>
            </optgroup>
            <optgroup label="Excitation">
              <option value="label_drive" title="Version 0.36">Drive + Auto</option>
              <option value="label_shape" title="Version 0.36">Envelope + Auto</option>
            </optgroup>
            <optgroup label="Energy">
              <option value="label_energy" title="Version 0.35">Energy + Auto</option>
              <option value="label_envelope" title="Version 0.35">Energy only</option>
            </optgroup>
            <optgroup label="Recorded techniques">
              <option value="label_auto" title="Version 0.34">Auto</option>
              <option value="label_plain">Plain / Straight</option>
              <option value="label_vibrato">Vibrato</option>
              <option value="label_slide">Slide</option>
              <option value="label_legato">Legato</option>
              <option value="label_both">Legato + vibrato</option>
              <option value="label_keys">MIDI switches · 0–5</option>
            </optgroup>
            <option value="perform" title="Version 0.32">Perform</option>
            <option value="inflect" title="Version 0.33">Inflect</option>
            <option value="interpret" title="Version 0.31">Interpret</option>
            <option value="capture" title="Version 0.30">Capture</option>
            <option value="legato">Legato · overlaps</option>
            <option value="slide">Slide · overlaps</option>
          </select>
        </label>
        <div id="techniqueHint" style="font-size:12px;line-height:1.4;margin:4px 0"></div>
      </div>
      <label id="memoryRow" style="grid-column:1/-1" title="Adapt note transitions to the recent phrase. Uncheck for the 0.20 model.">
        <input type="checkbox" id="phraseMemory"> Phrase memory
      </label>
      <label id="responseRow" style="grid-column:1/-1" title="Use this recording’s responses to changes in melody and pace. Uncheck for 0.21.">
        <input type="checkbox" id="playerResponse"> Player response
      </label>
      <label id="receiverRow" style="grid-column:1/-1" title="Habits adapts to musical context. Adaptive uses the previous player model.">
        Rendering
        <select id="receiverMode">
          <option value="habits" title="Version 0.24">Habits</option>
          <option value="adaptive" title="Version 0.23">Adaptive</option>
          <option value="standard" title="Version 0.22">Standard</option>
        </select>
      </label>
      <div role="status" id="phraseHint"></div>
    </div>
    <footer>Rows choose the timbre, columns the behavior. Your MIDI stays the same.</footer>
    <button type="button" class="capture btn">Capture another phrase</button>`;
  document.body.appendChild(box);
  const [a,b] = box.querySelectorAll('select');
  const matrix = box.querySelector('.matrix'), status = box.querySelector('p');
  let pairs = [], selected = [], recent = [], revision = 0;
  const source = id => pairs.find(p => p.id === id);
  const show = state => {
    box.hidden = !state;
    trigger.setAttribute('aria-expanded', String(state));
  };
  const protection = box.querySelector('#protectTimbre');
  const captureResponse = box.querySelector('#captureResponse');
  let adapted = false;
  async function setAdaptation(value) {
    captureResponse.disabled = true;
    try {
      const result = await window.pywebview.api.set_capture_response(!!value);
      if (!result.ok) throw Error('Could not update capture response');
      adapted = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { captureResponse.checked = adapted; captureResponse.disabled = !trained.checked; paint(); }
  }
  captureResponse.onchange = () => { setAdaptation(captureResponse.checked); captureResponse.blur(); };
  const portableBehavior = box.querySelector('#portableBehavior');
  let portableOn = false;
  async function setPortable(value) {
    portableBehavior.disabled = true;
    try {
      const result = await window.pywebview.api.set_portable_behavior(!!value);
      if (!result.ok) throw Error('Could not update boundary transfer');
      portableOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { portableBehavior.checked = portableOn; portableBehavior.disabled = !trained.checked; paint(); }
  }
  portableBehavior.onchange = () => { setPortable(portableBehavior.checked); portableBehavior.blur(); };
  const heldBehavior = box.querySelector('#heldBehavior');
  let heldOn = false;
  async function setHeld(value) {
    heldBehavior.disabled = true;
    try {
      const result = await window.pywebview.api.set_held_actions(!!value);
      if (!result.ok) throw Error('Could not update boundary transfer');
      heldOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { heldBehavior.checked = heldOn; heldBehavior.disabled = !trained.checked; paint(); }
  }
  heldBehavior.onchange = () => { setHeld(heldBehavior.checked); heldBehavior.blur(); };
  const sequenceBehavior = box.querySelector('#sequenceBehavior');
  let sequenceOn = false;
  async function setSequence(value) {
    sequenceBehavior.disabled = true;
    try {
      const result = await window.pywebview.api.set_sequence_motion(!!value);
      if (!result.ok) throw Error('Could not update action sequence');
      sequenceOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { sequenceBehavior.checked = sequenceOn; sequenceBehavior.disabled = !trained.checked; paint(); }
  }
  const responseControl = box.querySelector('#responseControl');
  let responseOn = false;
  async function setResponseControl(value) {
    responseControl.disabled = true;
    try {
      const result = await window.pywebview.api.set_response_control(!!value);
      if (!result.ok) throw Error('Could not update receiver calibration');
      responseOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { responseControl.checked = responseOn; responseControl.disabled = !trained.checked; paint(); }
  }

  const contextControl = box.querySelector('#contextControl');
  let contextOn = false;
  async function setContext(value) {
    contextControl.disabled = true;
    try {
      const result = await window.pywebview.api.set_context_response(!!value);
      if (!result.ok) throw Error('Could not update support response');
      contextOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { contextControl.checked = contextOn; contextControl.disabled = !trained.checked; paint(); }
  }
  const breathControl = box.querySelector('#breathControl');
  let breathOn = false;
  async function setBreath(value) {
    breathControl.disabled = true;
    try {
      const result = await window.pywebview.api.set_breath_response(!!value);
      if (!result.ok) throw Error('Could not update breath response');
      breathOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { breathControl.checked = breathOn; breathControl.disabled = !trained.checked; paint(); }
  }
  const targetControl = box.querySelector('#targetControl');
  let targetOn = false;
  async function setTarget(value) {
    targetControl.disabled = true;
    try {
      const result = await window.pywebview.api.set_target_response(!!value);
      if (!result.ok) throw Error('Could not update target response');
      targetOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { targetControl.checked = targetOn; targetControl.disabled = !trained.checked; paint(); }
  }
  const positionControl = box.querySelector('#positionControl');
  let positionOn = false;
  async function setPosition(value) {
    positionControl.disabled = true;
    try {
      const result = await window.pywebview.api.set_position_response(!!value);
      if (!result.ok) throw Error('Could not update entry response');
      positionOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { positionControl.checked = positionOn; positionControl.disabled = !trained.checked; paint(); }
  }
  const structureControl = box.querySelector('#structureControl');
  let structureOn = false;
  async function setStructure(value) {
    structureControl.disabled = true;
    try {
      const result = await window.pywebview.api.set_structure_response(!!value);
      if (!result.ok) throw Error('Could not update excitation response');
      structureOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { structureControl.checked = structureOn; structureControl.disabled = !trained.checked; paint(); }
  }
  const tech81Control = box.querySelector('#tech81Control');
  let tech81On = false;
  async function setTech81(value) {
    tech81Control.disabled = true;
    try {
      const result = await window.pywebview.api.set_technique81(!!value);
      if (!result.ok) throw Error('Could not update technique response');
      tech81On = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { tech81Control.checked = tech81On; tech81Control.disabled = !trained.checked; paint(); }
  }
  const decisionControl = box.querySelector('#decisionControl');
  let decisionOn = false;
  async function setDecision82(value) {
    decisionControl.disabled = true;
    try {
      const result = await window.pywebview.api.set_decision82(!!value);
      if (!result.ok) throw Error('Could not update context decisions');
      decisionOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { decisionControl.checked = decisionOn; decisionControl.disabled = !trained.checked; paint(); }
  }
  decisionControl.onchange = () => { setDecision82(decisionControl.checked); decisionControl.blur(); };
  const profileControl = box.querySelector('#profileControl');
  let profileOn = false;
  async function setProfile83(value) {
    profileControl.disabled = true;
    try {
      const result = await window.pywebview.api.set_profile83(!!value);
      if (!result.ok) throw Error('Could not update recording profile');
      profileOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { profileControl.checked = profileOn; profileControl.disabled = !trained.checked; paint(); }
  }
  profileControl.onchange = () => { setProfile83(profileControl.checked); profileControl.blur(); };
  const trajectory86Control = box.querySelector('#trajectory86Control');
  let trajectory86On = false;
  async function setTrajectory86(value) {
    trajectory86Control.disabled = true;
    try {
      const result = await window.pywebview.api.set_trajectory86(!!value);
      if (!result.ok) throw Error('Could not update trajectory transfer');
      trajectory86On = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { trajectory86Control.checked = trajectory86On; trajectory86Control.disabled = !trained.checked; paint(); }
  }
  trajectory86Control.onchange = () => { setTrajectory86(trajectory86Control.checked); trajectory86Control.blur(); };
  const evidence87Control = box.querySelector('#evidence87Control');
  let evidence87On = false;
  async function setEvidence87(value) {
    evidence87Control.disabled = true;
    try {
      const result = await window.pywebview.api.set_evidence87(!!value);
      if (!result.ok) throw Error('Could not update gesture selection');
      evidence87On = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { evidence87Control.checked = evidence87On; evidence87Control.disabled = !trained.checked; paint(); }
  }
  evidence87Control.onchange = () => { setEvidence87(evidence87Control.checked); evidence87Control.blur(); };
  const sequence88Control = box.querySelector('#sequence88Control');
  let sequence88On = false;
  async function setSequence88(value) {
    sequence88Control.disabled = true;
    try {
      const result = await window.pywebview.api.set_sequence88(!!value);
      if (!result.ok) throw Error('Could not update action timing');
      sequence88On = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { sequence88Control.checked = sequence88On; sequence88Control.disabled = !trained.checked; paint(); }
  }
  sequence88Control.onchange = () => { setSequence88(sequence88Control.checked); sequence88Control.blur(); };
  const phrase85Control = box.querySelector('#phrase85Control');
  let phrase85On = false;
  async function setPhrase85(value) {
    phrase85Control.disabled = true;
    try {
      const result = await window.pywebview.api.set_phrase85(!!value);
      if (!result.ok) throw Error('Could not update recording touch');
      phrase85On = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { phrase85Control.checked = phrase85On; phrase85Control.disabled = !trained.checked; paint(); }
  }
  phrase85Control.onchange = () => { setPhrase85(phrase85Control.checked); phrase85Control.blur(); };
  const touchControl = box.querySelector('#touchControl');
  let touchOn = false;
  async function setTouch84(value) {
    touchControl.disabled = true;
    try {
      const result = await window.pywebview.api.set_touch84(!!value);
      if (!result.ok) throw Error('Could not update recording touch');
      touchOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { touchControl.checked = touchOn; touchControl.disabled = !trained.checked; paint(); }
  }
  touchControl.onchange = () => { setTouch84(touchControl.checked); touchControl.blur(); };
  const flowControl = box.querySelector('#flowControl');
  let flowOn = false;
  async function setFlow(value) {
    flowControl.disabled = true;
    try {
      const result = await window.pywebview.api.set_flow_response(!!value);
      if (!result.ok) throw Error('Could not update support response');
      flowOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { flowControl.checked = flowOn; flowControl.disabled = !trained.checked; paint(); }
  }
  const supportControl = box.querySelector('#supportControl');
  let supportOn = false;
  async function setSupport(value) {
    supportControl.disabled = true;
    try {
      const result = await window.pywebview.api.set_support_response(!!value);
      if (!result.ok) throw Error('Could not update support response');
      supportOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { supportControl.checked = supportOn; supportControl.disabled = !trained.checked; paint(); }
  }
  const modalControl = box.querySelector('#modalControl');
  let modalOn = false;
  async function setModal(value) {
    modalControl.disabled = true;
    try {
      const result = await window.pywebview.api.set_modal_response(!!value);
      if (!result.ok) throw Error('Could not update modal response');
      modalOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { modalControl.checked = modalOn; modalControl.disabled = !trained.checked; paint(); }
  }
  const nonlinearControl = box.querySelector('#nonlinearControl');
  let nonlinearOn = false;
  async function setNonlinear(value) {
    nonlinearControl.disabled = true;
    try {
      const result = await window.pywebview.api.set_nonlinear_response(!!value);
      if (!result.ok) throw Error('Could not update nonlinear response');
      nonlinearOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { nonlinearControl.checked = nonlinearOn; nonlinearControl.disabled = !trained.checked; paint(); }
  }
  const choiceBehavior = box.querySelector('#choiceBehavior');
  let choiceOn = false;
  async function setChoice(value) {
    choiceBehavior.disabled = true;
    try {
      const result = await window.pywebview.api.set_action_choice(!!value);
      if (!result.ok) throw Error('Could not update action choice');
      choiceOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { choiceBehavior.checked = choiceOn; choiceBehavior.disabled = !trained.checked; paint(); }
  }
  const energyBehavior = box.querySelector('#energyBehavior');
  let energyOn = false;
  async function setEnergy(value) {
    energyBehavior.disabled = true;
    try {
      const result = await window.pywebview.api.set_energy_motion(!!value);
      if (!result.ok) throw Error('Could not update energy motion');
      energyOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { energyBehavior.checked = energyOn; energyBehavior.disabled = !trained.checked; paint(); }
  }
  sequenceBehavior.onchange = () => { setSequence(sequenceBehavior.checked); sequenceBehavior.blur(); };
  responseControl.onchange = () => { setResponseControl(responseControl.checked); responseControl.blur(); };
  contextControl.onchange = () => { setContext(contextControl.checked); contextControl.blur(); };
  breathControl.onchange = () => { setBreath(breathControl.checked); breathControl.blur(); };
  targetControl.onchange = () => { setTarget(targetControl.checked); targetControl.blur(); };
  positionControl.onchange = () => { setPosition(positionControl.checked); positionControl.blur(); };
  structureControl.onchange = () => { setStructure(structureControl.checked); structureControl.blur(); };
  tech81Control.onchange = () => { setTech81(tech81Control.checked); tech81Control.blur(); };
  flowControl.onchange = () => { setFlow(flowControl.checked); flowControl.blur(); };
  supportControl.onchange = () => { setSupport(supportControl.checked); supportControl.blur(); };
  modalControl.onchange = () => { setModal(modalControl.checked); modalControl.blur(); };
  nonlinearControl.onchange = () => { setNonlinear(nonlinearControl.checked); nonlinearControl.blur(); };
  choiceBehavior.onchange = () => { setChoice(choiceBehavior.checked); choiceBehavior.blur(); };
  energyBehavior.onchange = () => { setEnergy(energyBehavior.checked); energyBehavior.blur(); };

  const motionBehavior = box.querySelector('#motionBehavior');
  let motionOn = false;
  async function setMotion(value) {
    motionBehavior.disabled = true;
    try {
      const result = await window.pywebview.api.set_motion_paths(!!value);
      if (!result.ok) throw Error('Could not update continuous paths');
      motionOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { motionBehavior.checked = motionOn; motionBehavior.disabled = !trained.checked; paint(); }
  }
  motionBehavior.onchange = () => { setMotion(motionBehavior.checked); motionBehavior.blur(); };

  const resonantBehavior = box.querySelector('#resonantBehavior');
  let resonantOn = false;
  async function setResonant(value) {
    resonantBehavior.disabled = true;
    try {
      const result = await window.pywebview.api.set_resonant_actions(!!value);
      if (!result.ok) throw Error('Could not update gesture response');
      resonantOn = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { resonantBehavior.checked = resonantOn; resonantBehavior.disabled = !trained.checked; paint(); }
  }
  resonantBehavior.onchange = () => { setResonant(resonantBehavior.checked); resonantBehavior.blur(); };
  let guarded = false;
  async function setProtection(value) {
    protection.disabled = true;
    try {
      const result = await window.pywebview.api.set_timbre_protection(!!value);
      if (!result.ok) throw Error('Could not update timbre protection');
      guarded = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { protection.checked = guarded; protection.disabled = !trained.checked; }
  }
  protection.onchange = () => { setProtection(protection.checked); protection.blur(); };
  const trained = box.querySelector('#trainedSound');
  const resonance = box.querySelector('#capturedResonance');
  const detail = box.querySelector('#phraseDetail');
  const noise = box.querySelector('#toneNoise');
  const continuous = box.querySelector('#continuousTone');
  continuous.onchange = () => {
    const tone = app._pairNow || app.state.pairTimbre;
    if (tone && source(tone)?.continuous) app.pickTimbre(tone);
    continuous.blur();
    paint();
  };
  const contrast = box.querySelector('#contrastTone');
  contrast.onchange = () => {
    const tone = app._pairNow || app.state.pairTimbre;
    if (tone && source(tone)?.contrast) app.pickTimbre(tone);
    contrast.blur();
    paint();
  };
  const pitchSpan = box.querySelector('#spanTone');
  pitchSpan.onchange = () => {
    const tone = app._pairNow || app.state.pairTimbre;
    if (tone && source(tone)?.span) app.pickTimbre(tone);
    pitchSpan.blur();
    paint();
  };
  const acoustic = box.querySelector('#acousticTone');
  acoustic.onchange = () => {
    const tone = app._pairNow || app.state.pairTimbre;
    if (tone && source(tone)?.acoustic) app.pickTimbre(tone);
    acoustic.blur();
    paint();
  };
  const dynamic = box.querySelector('#dynamicTone');
  dynamic.onchange = () => {
    const tone = app._pairNow || app.state.pairTimbre;
    if (tone && source(tone)?.dynamic) app.pickTimbre(tone);
    dynamic.blur();
    paint();
  };
  const register = box.querySelector('#registerShape');
  register.onchange = () => {
    const tone = app._pairNow || app.state.pairTimbre;
    if (tone && source(tone)?.register) app.pickTimbre(tone);
    register.blur();
    paint();
  };
  const coupling = box.querySelector('#gestureColour');
  coupling.onchange = () => {
    const tone = app._pairNow || app.state.pairTimbre;
    if (tone && source(tone)?.detail) app.pickTimbre(tone);
    coupling.blur();
    paint();
  };
  noise.onchange = () => {
    const tone = app._pairNow || app.state.pairTimbre;
    if (tone && source(tone)?.detail) app.pickTimbre(tone);
    noise.blur();
    paint();
  };
  detail.onchange = () => {
    const tone = app._pairNow || app.state.pairTimbre;
    if (tone && source(tone)?.detail) app.pickTimbre(tone);
    detail.blur();
    paint();
  };
  resonance.onchange = () => {
    const tone = app._pairNow || app.state.pairTimbre;
    if (tone && source(tone)?.resonance) app.pickTimbre(tone);
    resonance.blur();
    paint();
  };
  trained.onchange = () => {
    const tone = app._pairNow || app.state.pairTimbre;
    if (tone && !tone.startsWith('tone:')) app.pickTimbre(tone);
    paint();
    app.saveSessionSoon();
    trained.blur();
  };
  const follow = box.querySelector('#followTake'), restart = box.querySelector('#restartTake');
  const hint = box.querySelector('#phraseHint');
  const learn = box.querySelector('#learnedBehavior');
  let count = 0, enabled = false, saving = false;
  let transitions = 0, learned = false, memory = false, available = false;
  let adaptive = false, habits = false, supported = false;
  const receiver = box.querySelector('#receiverMode');
  const technique = box.querySelector('#techniqueMode');
  let mode = 'off', evidence = {};
  async function setTechnique(value) {
    if (saving) return;
    saving = true;
    technique.disabled = true;
    try {
      const result = await window.pywebview.api.set_technique_mode(value);
      if (!result.ok) throw Error('Could not change technique');
      mode = result.mode;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { saving = false; paint(); }
  }
  technique.onchange = () => { setTechnique(technique.value); technique.blur(); };
  const joins = box.querySelector('#articulation');
  let contextual = false, canJoin = false;
  async function setArticulation(value) {
    if (saving) return;
    saving = true;
    joins.disabled = true;
    try {
      const result = await window.pywebview.api.set_articulation(!!value);
      if (!result.ok) throw Error('Could not change articulation');
      contextual = !!result.enabled;
      app.saveSessionSoon();
    } catch (err) { app.toast(String(err), 'err'); }
    finally { saving = false; paint(); }
  }
  joins.onchange = () => { setArticulation(joins.checked); joins.blur(); };
  async function setReceiver(value, useHabits=false) {
    if (saving) return;
    saving = true;
    paint();
    try {
      const result = await window.pywebview.api.set_receiver_response(value, useHabits);
      if (!result.ok) throw new Error(result.msg);
      adaptive = result.enabled;
      habits = !!result.habits;
      app.saveSessionSoon();
    } catch(e) { app.toast('Could not change rendering','err'); }
    finally { saving = false; paint(); }
  }
  receiver.onchange = () => { setReceiver(receiver.value!=='standard', receiver.value==='habits'); receiver.blur(); };
  let personal = false, fitted = false;
  const response = box.querySelector('#playerResponse');
  async function setResponse(value) {
    if (saving) return;
    saving = true;
    paint();
    try {
      const result = await window.pywebview.api.set_player_response(value);
      if (!result.ok) throw new Error(result.msg);
      personal = result.enabled;
      app.saveSessionSoon();
    } catch(e) { app.toast('Could not update Player response','err'); }
    finally { saving = false; paint(); }
  }
  response.onchange = () => { setResponse(response.checked); response.blur(); };
  const remember = box.querySelector('#phraseMemory');
  async function setMemory(value) {
    if (saving) return;
    saving = true;
    paint();
    try {
      const result = await window.pywebview.api.set_phrase_memory(value);
      if (!result.ok) throw new Error(result.msg);
      memory = result.enabled;
      app.saveSessionSoon();
    } catch(e) { app.toast('Could not update Phrase memory','err'); }
    finally { saving = false; paint(); }
  }
  remember.onchange = () => { setMemory(remember.checked); remember.blur(); };
  async function setLearned(value) {
    if (saving) return;
    saving = true;
    paint();
    try {
      const result = await window.pywebview.api.set_learned_behavior(value);
      if (!result.ok) throw new Error(result.msg);
      learned = result.enabled;
      app.saveSessionSoon();
    } catch(e) { app.toast('Could not update Learned behavior','err'); }
    finally { saving = false; paint(); }
  }
  learn.onchange = () => { setLearned(learn.checked); learn.blur(); };
  async function setFollow(value) {
    if (saving) return;
    saving = true;
    paint();
    try {
      const result = await window.pywebview.api.set_follow_take(value);
      if (!result.ok) throw new Error(result.msg);
      if (value && enabled) app.toast('Gesture history reset');
      enabled = result.enabled;
      app.saveSessionSoon();
    } catch(e) { app.toast('Could not update Follow take','err'); }
    finally { saving = false; paint(); }
  }
  follow.onchange = () => { setFollow(follow.checked); follow.blur(); };
  restart.onclick = () => { setFollow(true); restart.blur(); };
  function paint() {
    const reason = !document.getElementById('quillExpressive').checked ? 'Turn on Expressive keys.'
      : app.poly ? 'Switch to Solo to follow a phrase.'
      : count < 2 ? 'Select a multi-note Capture to follow its accents and transitions.' : '';
    const active = enabled && !reason;
    trigger.dataset.mode = active ? 'Phrase' : '';
    follow.checked = enabled;
    follow.disabled = saving || (!!reason && !enabled);
    restart.disabled = saving || !active;
    hint.textContent = reason ? (enabled ? 'Paused · ' : '') + reason :
      count+' gestures · One per key, in order. Loops at the end. Rest 1.2 s to restart.';
    if (box.hidden) return;
    const tone = app._pairNow || app.state.pairTimbre;
    const behavior = app._live || '';
    const current = source(tone);
    protection.disabled = !trained.checked;
    captureResponse.disabled = !trained.checked;
    portableBehavior.disabled = !trained.checked;
    box.querySelector('#captureStatus').textContent =
      !trained.checked || app._liveProxy !== tone || !app.state.captureSpectrum
      ? '· needs a new Auto DDSP tone in Balanced or Clean'
      : !active ? '· needs Follow take in Solo' : '· profile ready';
    box.querySelector('#resonanceRow').hidden = !current?.resonance || !trained.checked;
    resonance.disabled = app._liveProxy !== tone;
    box.querySelector('#detailRow').hidden = !current?.detail || !trained.checked;
    box.querySelector('#noiseRow').hidden = !current?.detail || !trained.checked || !detail.checked || !resonance.checked;
    noise.disabled = app._liveProxy !== tone;
    box.querySelector('#couplingRow').hidden = box.querySelector('#noiseRow').hidden ||
      !current?.native || noise.value === 'original';
    box.querySelector('#registerRow').hidden = box.querySelector('#noiseRow').hidden ||
      !current?.register || noise.value === 'original';
    register.disabled = noise.disabled;
    box.querySelector('#dynamicRow').hidden = box.querySelector('#registerRow').hidden ||
      !current?.dynamic || !register.checked;
    dynamic.disabled = noise.disabled;
    box.querySelector('#acousticRow').hidden = !current?.acoustic || !resonance.checked ||
      !detail.checked || noise.value==='original' || !trained.checked;
    acoustic.disabled = noise.disabled;
    box.querySelector('#spanRow').hidden = box.querySelector('#acousticRow').hidden ||
      !current?.span || !acoustic.checked;
    pitchSpan.disabled = noise.disabled;
    box.querySelector('#continuousRow').hidden = box.querySelector('#spanRow').hidden ||
      !current?.continuous || !pitchSpan.checked;
    continuous.disabled = noise.disabled;
    box.querySelector('#contrastRow').hidden = box.querySelector('#continuousRow').hidden ||
      !current?.contrast || !continuous.checked;
    contrast.disabled = noise.disabled;
    coupling.disabled = noise.disabled || !active;
    detail.disabled = app._liveProxy !== tone || !resonance.checked || !active;
    const capable = current?.native && current.detail && trained.checked && resonance.checked &&
      detail.checked && app._liveProxy === tone;
    const adapting = learned && active && capable && transitions > 0;
    energyBehavior.disabled = !trained.checked;
    choiceBehavior.disabled = !trained.checked;
    sequenceBehavior.disabled = !trained.checked;
    box.querySelector('#sequenceStatus').textContent = !sequenceOn ? '' :
      !choiceOn || !energyOn || !motionOn || !adapted || !resonantOn || !heldOn || !adapting || !contextual || mode !== 'label_factor61'
      ? '· needs Action choice and its Solo settings' :
      evidence.links70 === undefined ? '· no sustained take' :
      '· '+evidence.links70+' transitions · '+(evidence.body70 ? 'shared contour' : 'individual contours');
    responseControl.disabled = !trained.checked;
    box.querySelector('#responseControlStatus').textContent = !responseOn ? '' :
      !sequenceOn || !choiceOn || !energyOn || !motionOn || !adapted || !resonantOn || !heldOn || !adapting || !contextual || mode !== 'label_factor61'
      ? '· needs Continuous gestures and its Solo settings' :
      !evidence.support71 ? '· no sustained evidence' : '· '+evidence.support71+' long candidates';
    contextControl.disabled = !trained.checked;
    box.querySelector('#contextStatus').textContent = !contextOn ? '' :
      !flowOn || !supportOn || !modalOn || !current?.native || !trained.checked || mode!=='label_factor61' ? '· needs Within-note motion and Native Solo' : '· evidence dependent';
    breathControl.disabled = !trained.checked;
    box.querySelector('#breathStatus').textContent = !breathOn ? '' :
      !contextOn || !flowOn || !supportOn || !modalOn || !current?.native || !trained.checked || mode!=='label_factor61' ? '· needs Context & sustain and Native Solo' : '· evidence dependent';
    targetControl.disabled = !trained.checked;
    box.querySelector('#targetStatus').textContent = !targetOn ? '' :
      !breathOn || !contextOn || !flowOn || !supportOn || !modalOn || !current?.native || !trained.checked || mode!=='label_factor61' ? '· needs Breath & motion and Native Solo' : '· evidence dependent';
    positionControl.disabled = !trained.checked;
    box.querySelector('#positionStatus').textContent = !positionOn ? '' :
      !targetOn || !breathOn || !contextOn || !flowOn || !supportOn || !modalOn || !current?.native || !trained.checked || mode!=='label_factor61' ? '· needs Target response and Native Solo' : '· evidence dependent';
    structureControl.disabled = !trained.checked;
    box.querySelector('#structureStatus').textContent = !structureOn ? '' :
      !positionOn || !targetOn || !breathOn || !contextOn || !flowOn || !supportOn || !modalOn || !current?.native || !trained.checked || mode!=='label_factor61' ? '· needs Entry & dynamics and Native Solo' : '· evidence dependent';
    tech81Control.disabled = !trained.checked;
    box.querySelector('#tech81Status').textContent = !tech81On ? '' :
      !breathOn || !heldOn || !current?.native || !trained.checked || mode!=='label_factor61' ? '· needs Develop held notes, Breath & motion and Native Solo' :
      evidence.periodic81 == null ? '· waiting for capture' :
      '· candidates V '+evidence.periodic81+' · S '+evidence.glides81+' · L '+evidence.joins81;
    decisionControl.disabled = !trained.checked;
    box.querySelector('#decisionStatus').textContent = !decisionOn ? '' :
      firstOff(1) ? firstOff(1) : '· uses the gesture candidates';
    profileControl.disabled = !trained.checked;
    box.querySelector('#profileStatus').textContent = !profileOn ? '' :
      firstOff(2) ? firstOff(2) :
      evidence.periodic83 == null ? '· waiting for capture' :
      '· candidates V '+evidence.periodic83+' · S '+evidence.slides83+' · L '+evidence.joins83+' · reattack '+evidence.breaks83;
    trajectory86Control.disabled = !trained.checked;
    box.querySelector('#trajectory86Status').textContent = !trajectory86On ? '' :
      firstOff(5) ? firstOff(5) :
      !current?.native || !heldOn || !breathOn || mode!=='label_factor61' ? '· needs Native Solo & automatic actions' :
      evidence.chains86 == null ? '· waiting for capture' :
      '· '+evidence.chains86+' vibrato runs · '+evidence.slides86+' slide candidates';
    evidence87Control.disabled = !trained.checked;
    box.querySelector('#evidence87Status').textContent = !evidence87On ? '' :
      firstOff(6) ? firstOff(6) :
      !current?.native || !heldOn || !breathOn || mode!=='label_factor61' ? '· needs Native Solo & automatic actions' :
      evidence.chains87 == null ? '· waiting for capture' :
      '· '+evidence.chains87+' vibrato runs · '+evidence.slides87+' slides · '+evidence.joins87+' joins'+(evidence.checked87?'':' · legacy capture');
    sequence88Control.disabled = !trained.checked;
    box.querySelector('#sequence88Status').textContent = !sequence88On ? '' :
      firstOff(7) ? firstOff(7) :
      !current?.native || !heldOn || !breathOn || mode!=='label_factor61' ? '· needs Native Solo & automatic actions' :
      evidence.intervals88 == null ? '· waiting for capture' : '· '+evidence.intervals88+' slide intervals';
    phrase85Control.disabled = !trained.checked;
    box.querySelector('#phrase85Status').textContent = !phrase85On ? '' :
      firstOff(4) ? firstOff(4) :
      !current?.native || !heldOn || !breathOn || mode!=='label_factor61' ? '· needs Native Solo & automatic actions' :
      !(evidence.notes85 >= 6) ? '· insufficient notes' :
      '· '+evidence.notes85+' notes · '+evidence.holds85+' sustained';
    touchControl.disabled = !trained.checked;
    box.querySelector('#touchStatus').textContent = !touchOn ? '' :
      firstOff(3) ? firstOff(3) :
      !current?.native || !heldOn || !breathOn || mode!=='label_factor61' ? '· needs Native Solo & automatic actions' :
      !(evidence.edges84 >= 4) ? '· insufficient transitions' :
      '· '+evidence.edges84+' observations · context weight '+Math.round(100*evidence.weight84)+'%';
    flowControl.disabled = !trained.checked;
    box.querySelector('#flowStatus').textContent = !flowOn ? '' :
      !supportOn || !modalOn || !current?.native || !trained.checked || mode!=='label_factor61' ? '· needs Sustained excitation and Native Solo' : '· evidence dependent';
    supportControl.disabled = !trained.checked;
    box.querySelector('#supportStatus').textContent = !supportOn ? '' :
      !modalOn || !current?.native || !trained.checked || mode!=='label_factor61' ? '· needs Modal attack and Native Solo' : '· evidence dependent';
    modalControl.disabled = !trained.checked;
    box.querySelector('#modalStatus').textContent = !modalOn ? '' :
      !current?.modal73 || !trained.checked ? '· bypass · no measured modes' : '· measured modes';
    nonlinearControl.disabled = !trained.checked;
    box.querySelector('#nonlinearStatus').textContent = !nonlinearOn ? '' :
      !responseOn || !sequenceOn || !choiceOn || !energyOn || !motionOn || !adapted || !resonantOn || !heldOn || !adapting || !contextual || mode !== 'label_factor61'
      ? '· needs Receiver calibration and its Solo settings' :
      !evidence.support71 ? '· previous path · sparse take' : '· supported sustained actions';
    box.querySelector('#choiceStatus').textContent = !choiceOn ? '' :
      !energyOn || !motionOn || !adapted || !resonantOn || !heldOn || !adapting || !contextual || mode !== 'label_factor61'
      ? '· needs Energy motion and its Solo settings' :
      evidence.choices69 === undefined ? '· no sustained take' :
      '· '+evidence.choices69+' candidates · '+evidence.excluded69+' screened out · '+(evidence.learned69?'learned':'local');
    box.querySelector('#energyStatus').textContent = !energyOn ? '' :
      !motionOn || !adapted || !resonantOn || !heldOn || !adapting || !contextual || mode !== 'label_factor61'
      ? '· needs Continuous paths and its Solo settings' :
        evidence.efforts68 === undefined ? '· no sustained take' :
        '· '+evidence.efforts68+' gestures · '+evidence.pulses68+' level / '+evidence.tilts68+' spectral cycles';
    motionBehavior.disabled = !trained.checked;
    box.querySelector('#motionStatus').textContent = !motionOn ? '' :
      !adapted || !resonantOn || !heldOn || !adapting || !contextual || mode !== 'label_factor61'
      ? '· needs Capture response, Gesture response and Solo' :
        evidence.paths67 === undefined ? '· no sustained take' :
        '· '+evidence.paths67+' runs · '+evidence.edges67+' joins';
    resonantBehavior.disabled = !trained.checked;
    box.querySelector('#resonantStatus').textContent = !resonantOn ? '' :
      !heldOn || !adapting || !contextual || mode !== 'label_factor61'
      ? '· needs Develop held notes and its Solo settings'
      : evidence.recovered66 === undefined ? '· no sustained take' :
        '· '+evidence.recovered66+' additional waves · '+evidence.envelopes66+' envelopes';
    heldBehavior.disabled = !trained.checked;
    box.querySelector('#heldStatus').textContent = !heldOn ? '' :
      !adapting || !contextual || mode !== 'label_factor61'
      ? '· requires Solo, Follow take, Learned behavior, Contextual joins and Separate notes and gestures'
      : evidence.held65_curves === undefined ? '· no sustained take' :
        '· '+evidence.held65_waves+' waves · '+evidence.held65_glides+' glides · '+evidence.held65_curves+' envelopes';
    box.querySelector('#portableStatus').textContent = !portableOn ? '' :
      !adapting || !contextual || mode !== 'label_factor61'
      ? '· needs Solo, Follow take, Learned behavior, Contextual joins and Separate notes and gestures'
      : !evidence.boundary64_count ? '· insufficient transitions' :
        '· '+evidence.boundary64_count+' transitions · '+(evidence.portable_prior ? 'shared + take' : 'take only');
    box.querySelector('#memoryRow').hidden = !learned || !available;
    remember.checked = memory && available;
    remember.disabled = saving || !adapting || !available;
    box.querySelector('#responseRow').hidden = !learned || !available || !memory || !fitted;
    response.checked = personal && fitted;
    response.disabled = remember.disabled || !memory || !fitted;
    const personalActive = adapting && memory && available && personal && fitted;
    box.querySelector('#receiverRow').hidden = !personalActive;
    receiver.disabled = saving || !personalActive;
    receiver.options[0].disabled = !supported;
    receiver.value = habits && supported ? 'habits' : adaptive ? 'adaptive' : 'standard';
    box.querySelector('#articulationRow').hidden = !learned;
    box.querySelector('#techniqueRow').hidden = !current?.native;
    technique.value = mode;
    technique.disabled = saving || !active || !capable || evidence.vibrato == null;
    const {vibrato:v, slide:s, legato:l} = evidence;
    box.querySelector('#techniqueHint').textContent = technique.disabled
      ? 'Requires Native DDSP, resonance, detail and Follow take in Solo.'
      : (tech81On && mode==='label_factor61' ? 'Legacy pool · ' : '') +
        'Vibrato '+v+' · Slide '+s+' · Legato '+l+' candidates. ' +
        (mode === 'off' ? 'Choose Capture or Interpret to enable.' :
         ['label_factor61','label_intent60','label_grace60','label_shape59','label_course','label_residual','label_residual_context','label_stable','label_contour56','label_evolution','label_context','label_chain','label_sequence','label_gesture','label_unified','label_articulation','label_continuous','label_fidelity','label_response','label_identity','label_motion','label_evidence','label_arc','label_transfer','label_palette','label_contour','label_link','label_order','label_track','label_lift'].includes(mode) ?
           (!evidence.linked_count ? 'No supported joint contours. Using existing controls.' :
             evidence.linked_count+' linked contours. '+
             ({label_factor61:'Follow played notes and carry pressure across transitions. '+(evidence.pressure_edges||0)+' measured boundaries · '+(evidence.portable_edges||0)+' likely ornaments. Uncertain steps retain motion without a new note.',
               label_intent60:'Follow MIDI. '+(evidence.stepped_free||0)+' of '+(evidence.stepped_total||0)+' stepped candidates repeat at different pitches and are brief. '+(evidence.action_channels||0)+' context channels supported.',
               label_grace60:'Allow the reference to add intermediate pitches. These may belong to its melody.',
               label_shape59:(evidence.edge_counts ? 'Direct / glide / stepped candidates '+evidence.edge_counts.join(' / ')+'. ' : 'Limited transition evidence. ')+(evidence.scale_notes ? evidence.scale_notes+' reference holds for depth.' : 'Using existing sustain depth.'),
               label_course:evidence.course_edges != null ? evidence.course_edges+' measured transitions · '+evidence.course_context+' context-sensitive estimates. Written labels and CC1 have priority.' : 'Limited evidence. Using existing gestures.',
               label_residual:evidence.signature_notes ? evidence.signature_notes+' moving notes · take offset '+evidence.signature_depth.toFixed(1)+' cents / '+evidence.signature_rate.toFixed(2)+' Hz. Original gestures keep their phase.' : 'Insufficient sustained motion. Using Stable transitions.',
               label_residual_context:evidence.signature_notes ? 'Experimental. Adjust the take offset using recent intervals and timing.' : 'Insufficient sustained motion. Using Stable transitions.',
               label_stable:'Timing changes are softened for gesture selection. Key timing stays live.',
               label_contour56:evidence.entry_notes ? evidence.entry_notes+' entries · down / up '+evidence.entry_support.join(' / ')+(evidence.entry_mix[0] ? (evidence.entry_mix[1] ? ' · context.' : ' · direction.') : ' · low confidence, unchanged.') : 'Sparse entries. Using existing transitions.',
               label_evolution:evidence.evolution_notes ? evidence.evolution_active+' / '+evidence.evolution_notes+' holds with periodic motion · history weight '+evidence.evolution_weight.toFixed(2) : 'Sparse holds. Using Learned accents.',
               label_context:evidence.context_examples ? evidence.context_examples+' transitions · down / repeat / up: '+evidence.context_support.join(' / ') : 'Sparse context. Using Connected accents.',
               label_chain:'Fast moves · '+(evidence.chain_moves||0)+' / linked · '+(evidence.chain_links||0)+' / accents · '+(evidence.accents||0),
               label_sequence:'Fast moves · '+(evidence.sequence_moves||0)+' / linked · '+(evidence.sequences||0)+(evidence.sustain_pool?' / sustain pool':''),
                label_gesture:'Fast moves · '+(evidence.fast_moves||0)+' / sustained shapes · '+(evidence.slow_bodies||0),
               label_unified:'Sustain & pulse · '+(evidence.excitation_shapes||0)+' measured envelopes',
               label_articulation:'Energy contours · '+(evidence.articulation_steps||0)+' extra stable steps',
               label_continuous:'Linked action dynamics · evolving turns · '+(evidence.continuous_joins||0)+' additional voiced connections',
               label_fidelity:'Measured turns and connections · guarded instrument attack. '+(evidence.motion_edges||0)+' connected transitions',
               label_response:'Relative dynamics · uses the timbre response when fitted, otherwise Timbre identity. '+(evidence.motion_edges||0)+' connected transitions',
               label_identity:'Sustained gestures · receiver timbre · '+(evidence.motion_edges||0)+' connected transitions',
               label_motion:(evidence.motion_edges||0)+' connected transitions · '+(evidence.motion_slides||0)+' glide candidates · '+(evidence.motion_peaks||0)+' contours with recovered peaks',
               label_evidence:(evidence.evidence_rows||0)+' gestures · '+(evidence.wide_count||0)+' wide contours · '+(evidence.voiced_joins||0)+' voiced boundaries · '+(evidence.voiced_slides||0)+' glides',
               label_arc:evidence.transfer_rows ? evidence.transfer_rows+' gestures. Shape pressure and dynamics across successive notes.' : 'Sparse recording. Using Continuity.',
              label_transfer:evidence.transfer_rows ? evidence.transfer_rows+' gestures. Follow the new phrase without tracking the source score.' : 'Sparse recording. Using Continuity.',
              label_palette:evidence.transfer_rows ? 'Use the take distribution without phrase conditioning.' : 'Sparse recording. Using Continuity.',
              label_contour:'Follow changing tempo. '+evidence.restarts+' repeated entries, '+evidence.continuations+' held continuations.',label_lift:'Use the captured separation on key release.',label_track:'Match recent intervals and timing.',label_link:'Match a sustained gesture by touch.',
               label_order:'Advance one source note per key. Rest 1.2 s to restart.'})[mode]+' Written labels and CC1 take priority.') :
         ['label_flow','label_path'].includes(mode) ?
           (evidence.flow_count ? evidence.flow_count+' captured contours. Hold a key to follow motion. '+
             (mode === 'label_flow' ? 'Dynamic DDSP response.' : 'Earlier DDSP response.') :
             'No supported sustained motion. Using Mixed Auto when available.') :
         ['label_mixed','label_events','label_sustain','label_pulsed','label_impact'].includes(mode) ?
           (!evidence.local ? 'No supported contour. Using Auto.' :
            'Available: '+Object.keys(evidence.local).join(' / ')+'. '+
            (['label_mixed','label_events'].includes(mode) ?
              'Overlap to hold. Rearticulate quickly to pulse. Separate accents at 104+ for decay.' :
              (Object.hasOwn(evidence.local,mode.slice(6)) ? 'Selected envelope. Written roll labels take priority.' :
                'Requested envelope unavailable. Using Mixed Auto.'))) :
         ['label_drive','label_shape'].includes(mode) ?
            (!evidence.drive ? 'No reliable envelope. Using Auto.' :
             ({impact:'Free decay · '+evidence.drive_rate+' dB/s. Release to damp.',
               pulsed:'Intermittent · play separate notes to renew the attack.',
               sustain:'Sustained · hold to follow the captured motion.'})[evidence.drive] +
             (mode === 'label_drive' ? ' Dynamic DDSP drive.' : ' Envelope comparison.')) :
         ['label_energy','label_envelope'].includes(mode) ?
            (evidence.decay == null ? 'No reliable body contour. Use a longer take with distinct notes.' :
             (evidence.decay > 0 ? 'Free decay · '+evidence.decay+' dB/s. Release to damp. ' :
              'Sustained · follow recorded rise, body and release. ') +
             (mode === 'label_envelope' ? 'Keyboard ornaments off. ' : 'Automatic keyboard techniques. ') +
             'Roll follows written labels.') :
         mode.startsWith('label_') ? (
           ({label_auto: transitions >= 5 ? 'Hold to develop vibrato. CC1 0–19 off, 20–63 auto, 64–127 on.' : 'Short take. Use explicit labels.',
             label_keys:'Latch MIDI notes 0 Plain, 1 Vibrato, 2 Slide, 3 Legato, 4 Both, 5 Auto. Overlap to connect.',
             label_plain:'Separate attacks. No automatic ornament.',
             label_vibrato:'Hold for the recorded vibrato.',
             label_slide:'Overlap different pitches to slide.',
             label_legato:'Overlap different pitches to connect.',
             label_both:'Overlap, then hold for vibrato.'})[mode] +
           ' Verified glides: '+(evidence.transfers||0)+'. '+
           (!v && ['label_keys','label_vibrato','label_both','label_auto'].includes(mode) ? 'No verified vibrato. ' : '') +
           (!evidence.transfers && ['label_keys','label_slide'].includes(mode) ? 'No cross-note glide. Overlaps connect without sliding. ' : '') +
           (!l && ['label_legato','label_both','label_keys'].includes(mode) ? 'No measured join. Using normal handoff. ' : '') +
           'Live timbre roll follows its written labels.') :
         mode === 'inflect' ? (transitions >= 5 ?
           evidence.transfers+' glides · '+(evidence.scoops || 0)+' scoop candidates. Hold for evolving tone. CC1 20–63 auto, ≥ 64 vibrato.' :
           'Too few transitions. Use Capture.') :
         mode === 'perform' ? (transitions >= 5 ?
           evidence.transfers+' matched glides · '+(evidence.pooled?'shared placement':'local placement')+'. Hold for evolving tone. CC1 20–63 auto, ≥ 64 vibrato.' :
           'Too few transitions. Use Capture.') :
         mode === 'interpret' ? (transitions >= 5 ? 'Play unmarked Solo notes. CC1 ≤ 19 suppresses vibrato, 20–63 restores automatic choice, ≥ 64 requests it.' : 'Too few transitions for prediction. Use Capture.') :
          (v ? 'CC1 ≥ 64 before a note requests vibrato. ' : '') +
          (!s ? 'No verified glide. Overlaps use legato.' :
            mode === 'capture' ? 'Overlap 3–9 semitones at moderate speed to slide.' :
            mode === 'slide' ? 'Overlap different notes to slide.' : 'Overlap to connect without sliding.'));
    joins.checked = contextual && canJoin;
    joins.disabled = saving || !adapting || !canJoin;
    learn.checked = learned;
    learn.disabled = saving || (!learned && (!active || !capable || !transitions));
    if (adapting) {
      trigger.dataset.mode = personalActive ? 'Player' : memory && available ? 'Memory' : 'Learned';
      hint.textContent = transitions+' transitions · Play a new melody. Rhythm and pitch stay yours. Restart clears history.';
    } else if (active && (!capable || !transitions)) {
      hint.textContent += !capable ? ' For learning, enable Native DDSP, resonance and detail.' :
        ' Recorded order only. Learning needs five usable transitions.';
    }
    if (adapting) {
      if (!canJoin) hint.textContent += ' Contextual joins need more varied note changes.';
      else if (contextual) hint.textContent = transitions+' transitions · Overlap Solo keys to hear learned joins. Turn off to compare.';
    }
    const instant = !tone || tone.startsWith('tone:');
    box.querySelector('#modelHint').textContent = instant
      ? 'Instant tone selected. Choose a DDSP row to play a trained model.'
      : !trained.checked ? 'Original DDSP is off · keys use a spectral preview.'
      : app._liveProxy !== tone ? 'Waiting for the model…'
      : adapting && app.state.behReady ? 'Model ready · Learned behavior' + (memory && available ? ' · Phrase memory' : '') + (personalActive ? ' · Player response' : '') + (personalActive && adaptive ? (habits && supported ? ' · Habits' : habits ? ' · Adaptive (Habits unavailable)' : ' · Adaptive') : '')
      : active && app.state.behReady ? 'Model ready · Following recorded gestures'
      : 'Model ready · Classic uses the original dry render.';
    const pending = behavior && !app.state.behReady;
    const title = current ? current.label : app.timbreDisp(tone);
    if (pairs.length) {
      status.textContent = title+' × '+app.behDisp(behavior)+(pending?' · loading…':'');
    } else {
      status.textContent = 'Hold one note or play a solo phrase. Save it once to create both assets.';
    }
    for (const button of matrix.querySelectorAll('button')) {
      const on = button.dataset.tone === tone && button.dataset.behavior === behavior;
      button.setAttribute('aria-pressed', String(on));
    }
  }
  // Later layers build on earlier ones. Name the first one that still has to be switched on.
  function firstOff(count) {
    const layer = [[tech81On,'Vibrato · Slide · Legato'],[decisionOn,'Context decisions'],[profileOn,'Take profile'],[touchOn,'Articulation response'],
      [phrase85On,'Phrase dynamics'],[trajectory86On,'Technique trajectories'],[evidence87On,'Technique evidence']].slice(0,count).find(([on]) => !on);
    return layer ? '· turn on '+layer[1]+' first' : '';
  }
  function render() {
    selected = [a.value,b.value].filter(Boolean);
    const items = selected.map(source).filter(Boolean);
    matrix.replaceChildren();
    matrix.hidden = !items.length;
    matrix.style.gridTemplateColumns = '1.25fr repeat('+Math.max(1,items.length)+',1fr)';
    const cell = text => {
      const label = document.createElement('span');
      label.textContent = label.title = text;
      matrix.appendChild(label);
    };
    cell('');
    items.forEach(p => cell(handLabel(p.behavior)));
    items.forEach((t,i) => {
      cell(t.label);
      items.forEach((s,j) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = i===j ? 'Original' : 'Swapped';
        button.title = t.label+' timbre × '+handLabel(s.behavior)+' behavior';
        button.dataset.tone = t.id;
        button.dataset.behavior = s.behavior;
        button.onclick = () => {
          app.setPair(t.id,s.behavior);
          paint();
          button.blur();
        };
        matrix.appendChild(button);
      });
    });
    paint();
  }
  function choose(ids) {
    for (const [i,sel] of [a,b].entries()) {
      sel.replaceChildren();
      for (const p of pairs) sel.add(new Option(p.label,p.id));
      if (!ids[i]) sel.add(new Option('Add a capture',''));
      sel.value = ids[i] || '';
      sel.disabled = pairs.length < 2;
    }
    render();
  }
  [a,b].forEach((item,i) => {
    item.onchange = () => {
      if (a.value === b.value) [a,b][1-i].value = selected[i];
      render();
      item.blur();
    };
  });
  // This panel compares recordings, so a bundled one also shows its file name.
  function fileLabel(t) { const name = app.toneDisp(t.name); return name === app.assetName(t.name) && name !== t.name ? name+' ('+t.name+')' : name; }
  function handLabel(name) { const shown = app.behDisp(name); return shown === app.assetName(name) && shown !== name ? shown+' ('+name+')' : shown; }
  async function refresh(preferNew=false) {
    const api = window.pywebview && window.pywebview.api;
    if (!api || box.hidden) return;
    const stamp = ++revision;
    try {
      const [tones,behaviors,inst] = await Promise.all([
        api.list_tones(),api.list_behavior_sources(),api.list_instruments()
      ]);
      if (stamp !== revision) return;
      const have = n => behaviors.some(s => s.name===n && s.notes>=1);
      pairs = tones.filter(t => !t.builtin && t.behavior && have(t.behavior))
        .map(t => ({id:'tone:'+t.name, label:fileLabel(t), behavior:t.behavior}));
      const baked = tones.filter(t=>t.trained && inst.includes(t.trained) && have(t.behavior))
        .map(t=>({id:t.trained, native:t.native, modal73:t.modal73, register:t.register, dynamic:t.dynamic, acoustic:t.acoustic, span:t.span, continuous:t.continuous, contrast:t.contrast, resonance:t.resonance, detail:t.detail, label:fileLabel(t)+(t.automatic?' · Auto / '+t.native+' base':t.native?(t.resonance?' · Native 3 / ':t.detail?' · Native 2 / ':' · Native / ')+t.native:t.matched?(t.hybrid?' · Hybrid / ':' · Match / ')+t.matched:' · DDSP'), behavior:t.behavior}));
      pairs = [...baked,...pairs];
      const personal = pairs.map(p => p.id);
      for (const id of inst) {
        if (have(id) && behaviors.some(s=>s.builtin && s.name===id))
          pairs.push({id,label:app.timbreDisp(id),behavior:id});
      }
      const first = preferNew || !selected.length ? [...recent].reverse() : selected;
      const trainedId = id => {
        const t = tones.find(p=>'tone:'+p.name===id);
        return t && source(t.trained) ? t.trained : id;
      };
      const ids = [...new Set([...first.map(trainedId),...recent.map(trainedId),app._pairNow,...personal,...pairs.map(p=>p.id)])];
      const available = ids.filter(source);
      const firstId=available[0];
      const other=available.find(id=>source(id).behavior!==source(firstId).behavior);
      choose(other?[firstId,other]:available.slice(0,2));
    } catch(e) {
      status.textContent = 'Could not load saved pairs. Close and reopen this panel to retry.';
    }
  }
  function open(latest) {
    show(true);
    status.textContent = 'Loading recordings…';
    refresh(latest);
  }
  trigger.onclick = () => box.hidden ? open(false) : show(false);
  box.querySelector('header button').onclick = e => {
    show(false);
    if (e.detail) e.currentTarget.blur(); else trigger.focus();
  };
  box.querySelector('.capture').onclick = () => {
    show(false);
    window.pywebview.api.open_capture();
  };
  box.onkeydown = e => {
    if (e.key==='Escape') { show(false); e.stopPropagation(); }
    if (e.target.tagName==='SELECT') e.stopPropagation();
  };
  return {
    paint, refresh, setFollow, following: () => enabled,
    setSequence, sequenceEnabled: () => sequenceOn,
    setResponseControl, responseEnabled: () => responseOn,
    setContext, contextEnabled: () => contextOn,
    setBreath, breathEnabled: () => breathOn,
    setTarget, targetEnabled: () => targetOn,
    setPosition, positionEnabled: () => positionOn,
    setStructure, structureEnabled: () => structureOn,
    setTrajectory86, trajectory86Enabled: () => trajectory86On,
    setEvidence87, evidence87Enabled: () => evidence87On,
    setSequence88, sequence88Enabled: () => sequence88On,
    setPhrase85, phrase85Enabled: () => phrase85On,
    setTouch84, touchEnabled: () => touchOn,
    setProfile83, profileEnabled: () => profileOn,
    setDecision82, decisionEnabled: () => decisionOn,
    setTech81, tech81Enabled: () => tech81On,
    setFlow, flowEnabled: () => flowOn,
    setSupport, supportEnabled: () => supportOn,
    setModal, modalEnabled: () => modalOn,
    setNonlinear, nonlinearEnabled: () => nonlinearOn,
    setChoice, choiceEnabled: () => choiceOn,
    setEnergy, energyEnabled: () => energyOn,
    setMotion, motionEnabled: () => motionOn,
    setResonant, resonantEnabled: () => resonantOn,
    setHeld, heldEnabled: () => heldOn,
    setPortable, portableEnabled: () => portableOn,
    setProtection, protectedTone: () => guarded, setAdaptation, adaptedTone: () => adapted,
    trained: () => trained.checked,
    restoreModel(value) { trained.checked = value; },
    setLearned, learning: () => learned,
    setMemory, remembering: () => memory,
    setResponse, responding: () => personal,
    setTechnique, technique: () => mode,
    setArticulation, contextual: () => contextual,
    setReceiver, receiving: () => adaptive, usingHabits: () => habits,
    notes(n, usable=0, ready=false, responseReady=false, habitsReady=false, joinsReady=false, candidates={}) { evidence = candidates; canJoin = joinsReady; supported = habitsReady; fitted = responseReady; available = ready; count = n; transitions = usable; paint(); },
    saved(name) {
      recent = [...new Set(['tone:'+name,...recent])].slice(0,2);
      if (!box.hidden) refresh(true);
    },
    open: () => open(true)
  };
};
