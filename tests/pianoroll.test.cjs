const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

function loadRoll(script, api) {
  const noop = () => {};
  const context = new Proxy({}, { get: (_, key) =>
    key === 'createLinearGradient' ? () => ({ addColorStop: noop }) : noop });
  const canvas = {
    getContext: () => context,
    getBoundingClientRect: () => ({ width: 600, height: 200 }),
    addEventListener: noop,
  };
  const window = { addEventListener: noop, pywebview: { api }, quillWebApi: api };
  let init;
  const globals = { window, performance, document: { getElementById: id => id === 'prCanvas' ? canvas : null },
    setInterval: fn => { init = fn; }, clearInterval: noop, setTimeout: noop, clearTimeout: noop,
    requestAnimationFrame: noop };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '..', script), 'utf8'), globals);
  init();
  return window.quillPiano;
}

for (const script of ['ui/web/pianoroll.js']) {
  test(script + ' retains joined vibrato and shared boundaries through recording and restore', async () => {
    const rec = [
      { midi: 60, start: 0, len: 0.17, art: 'pluck' },
      { midi: 62, start: 0.17, len: 0.17, art: 'vibrato', legato: true },
      { midi: 67, start: 0.34, len: 0.20, art: 'slide' },
    ];
    const roll = loadRoll(script, {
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
