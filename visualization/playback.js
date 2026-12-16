"use strict";

function sampleIndexAt(samples, time, timestamp) {
  let low = 0;
  let high = samples.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (timestamp(samples[middle]) <= time) low = middle + 1;
    else high = middle;
  }
  return low - 1;
}

function createPlayback() {
  const listeners = new Set();
  let state = { first: 0, last: 0, time: 0, rate: 1, playing: false, following: false };
  let animationId;
  let previousFrame;

  function update(changes) {
    if (Object.entries(changes).every(([key, value]) => state[key] === value)) return false;
    state = { ...state, ...changes };
    for (const listener of listeners) listener(state);
    return true;
  }

  function stopAnimation() {
    if (animationId !== undefined) cancelAnimationFrame(animationId);
    animationId = previousFrame = undefined;
  }

  function animate(now) {
    const elapsed = previousFrame === undefined ? 0 : (now - previousFrame) / 1000;
    previousFrame = now;
    const time = Math.min(state.last, state.time + elapsed * state.rate);
    const playing = time < state.last;
    animationId = playing ? requestAnimationFrame(animate) : undefined;
    update({ time, playing });
  }

  function clamp(time, first = state.first, last = state.last) {
    return Math.max(first, Math.min(last, time));
  }

  return {
    get state() { return state; },
    subscribe(listener) {
      listeners.add(listener);
      listener(state);
      return () => listeners.delete(listener);
    },
    reset(following = false) {
      stopAnimation();
      update({ first: 0, last: 0, time: 0, following, playing: false });
    },
    setBounds(first, last) {
      const time = state.following ? last : clamp(state.time, first, last);
      const playing = state.playing && time < last;
      if (!playing) stopAnimation();
      return update({ first, last, time, playing });
    },
    setRate(rate) {
      if (Number.isFinite(rate) && rate > 0) update({ rate });
    },
    seek(time) {
      if (!Number.isFinite(time)) return;
      stopAnimation();
      update({ time: clamp(time), playing: false, following: false });
    },
    followLatest() {
      stopAnimation();
      update({ time: state.last, playing: false, following: true });
    },
    toggle() {
      if (state.playing) {
        stopAnimation();
        update({ playing: false });
      } else if (state.first < state.last) {
        previousFrame = undefined;
        animationId = requestAnimationFrame(animate);
        update({ time: state.time === state.last ? state.first : state.time, playing: true, following: false });
      }
    },
  };
}

function bindPlayback(playback, { play, seek, speed, follow }, render) {
  play.addEventListener("click", playback.toggle);
  seek.addEventListener("input", () => playback.seek(seek.valueAsNumber));
  speed.addEventListener("change", () => playback.setRate(Number(speed.value)));
  follow.addEventListener("click", playback.followLatest);
  return playback.subscribe(({ first, last, time, rate, playing, following }) => {
    seek.min = String(first);
    seek.max = String(last);
    seek.value = String(time);
    speed.value = String(rate);
    play.disabled = seek.disabled = speed.disabled = first === last;
    play.textContent = playing ? "Pause" : time === last && first < last ? "Replay" : "Play";
    follow.setAttribute("aria-pressed", String(following));
    render();
  });
}
