const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");

const source = readFileSync(path.join(__dirname, "../visualization/playback.js"), "utf8");

function setup() {
  let nextId = 0;
  const pending = new Map();
  const context = vm.createContext({
    requestAnimationFrame(callback) {
      pending.set(++nextId, callback);
      return nextId;
    },
    cancelAnimationFrame(id) {
      pending.delete(id);
    },
  });
  vm.runInContext(source, context);
  return {
    clock: vm.runInContext("createPlayback()", context),
    sampleIndexAt: vm.runInContext("sampleIndexAt", context),
    advance(now) {
      const callbacks = [...pending.values()];
      pending.clear();
      for (const callback of callbacks) callback(now);
    },
    pending,
  };
}

test("subscribers share the play, pause, seek, and rate changes", () => {
  const { clock, advance, pending } = setup();
  const map = [];
  const orbit = [];
  clock.setBounds(5, 9);
  clock.subscribe(state => map.push(state));
  const detach = clock.subscribe(state => orbit.push(state));
  clock.seek(6);
  clock.setRate(2);
  clock.toggle();
  advance(1000);
  advance(1500);
  assert.equal(map.at(-1).time, 7);
  assert.equal(orbit.at(-1), map.at(-1));
  detach();
  advance(2000);
  assert.equal(map.at(-1).time, 8);
  assert.equal(orbit.at(-1).time, 7);
  clock.seek(8.5);
  assert.equal(pending.size, 0);
  assert.equal(clock.state.playing, false);
  assert.equal(clock.state.time, 8.5);
  clock.toggle();
  advance(3000);
  advance(3400);
  assert.equal(clock.state.time, 9);
  assert.equal(clock.state.playing, false);
  clock.toggle();
  assert.equal(clock.state.time, 5);
});

test("following a growing feed and scrubbing buffered history use the same clock", () => {
  const { clock } = setup();
  clock.reset(true);
  clock.setBounds(1, 5);
  assert.equal(clock.state.time, 5);
  clock.seek(2);
  clock.setBounds(1, 6);
  assert.equal(clock.state.time, 2);
  clock.setBounds(3, 7);
  assert.equal(clock.state.time, 3);
  clock.followLatest();
  clock.setBounds(3, 8);
  assert.equal(clock.state.time, 8);
  clock.reset(true);
  assert.equal(clock.state.time, 0);
  assert.equal(clock.state.following, true);
});

test("time lookup uses the last sample at or before the playhead", () => {
  const { sampleIndexAt } = setup();
  const samples = [{ time: 2 }, { time: 2.1 }, { time: 5 }];
  const time = sample => sample.time;
  assert.equal(sampleIndexAt(samples, 1, time), -1);
  assert.equal(sampleIndexAt(samples, 2.1, time), 1);
  assert.equal(sampleIndexAt(samples, 4, time), 1);
  assert.equal(sampleIndexAt(samples, 5, time), 2);
});
