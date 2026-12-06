(() => {
  'use strict';
  const root = document.getElementById('sim-root');
  if (!root) return;
  const $ = id => document.getElementById(id);
  const save = $('sim-save'), load = $('sim-load'), compare = $('sim-compare');
  const a = $('sim-run-a'), b = $('sim-run-b');
  const status = $('sim-runs-status'), output = $('sim-comparison');
  const players = {
    A: { select: a, button: $('sim-play-a'), audio: $('sim-audio-a'), status: $('sim-play-a-status') },
    B: { select: b, button: $('sim-play-b'), audio: $('sim-audio-b'), status: $('sim-play-b-status') },
  };
  let runsById = new Map();
  const detailUrl = id => root.dataset.runUrlTemplate.replace('ID_PLACEHOLDER', encodeURIComponent(id));
  const audioUrl = id => root.dataset.runAudioUrlTemplate.replace('ID_PLACEHOLDER', encodeURIComponent(id));

  function updatePlayButton(key) {
    const player = players[key];
    const playing = !player.audio.paused && !player.audio.ended;
    player.button.textContent = playing ? `■ 실험 ${key} 중지` : `▶ 실험 ${key} 재생`;
    player.button.setAttribute('aria-pressed', String(playing));
  }
  function syncPlayer(key) {
    const player = players[key];
    const run = runsById.get(player.select.value);
    const source = run?.has_audio ? audioUrl(run.id) : null;
    if (player.audio.getAttribute('src') !== source) {
      player.audio.pause();
      player.audio.removeAttribute('src');
      if (source) player.audio.src = source;
      player.audio.load();
    }
    player.button.disabled = !source;
    player.status.textContent = !run ? '기록을 선택하세요.'
      : !source ? '이 기록에는 WAV가 없습니다.'
        : player.audio.paused ? '선택한 기록의 WAV를 재생합니다.' : '저장된 WAV를 재생하는 중입니다.';
    updatePlayButton(key);
  }

  async function json(url, options) {
    const response = await fetch(url, options);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || `요청 실패 (${response.status})`);
    return data;
  }
  function updateButtons() {
    load.disabled = !a.value;
    compare.disabled = !a.value || !b.value || a.value === b.value;
    syncPlayer('A');
    syncPlayer('B');
  }
  async function refresh(selected) {
    const rows = (await json(root.dataset.runsUrl)).runs;
    runsById = new Map(rows.map(run => [run.id, run]));
    const previousA = a.value, previousB = b.value;
    for (const select of [a, b]) {
      select.replaceChildren(new Option('기록 선택', ''));
      for (const row of rows) {
        const level = row.total_rl_db === null ? '수신 없음' : `${row.total_rl_db} dB`;
        const audio = row.has_audio ? 'WAV 있음' : 'WAV 없음';
        select.add(new Option(`${row.at_utc?.slice(0, 16).replace('T', ' ')} · ${row.radius_km} km · ${level} · ${audio} · ${row.id}`, row.id));
      }
    }
    const nextA = selected || previousA || rows[0]?.id || '';
    const nextB = previousB && previousB !== nextA ? previousB
      : selected && previousA !== nextA ? previousA : rows.find(run => run.id !== nextA)?.id || '';
    a.value = runsById.has(nextA) ? nextA : '';
    b.value = runsById.has(nextB) ? nextB : '';
    updateButtons();
    status.textContent = `${rows.length}개 청음 기록을 찾았습니다. 새 simulator 기록만 표시합니다.`;
  }
  function row(table, label, left, right) {
    const tr = table.insertRow();
    for (const value of [label, left, right]) {
      const td = tr.insertCell(); td.textContent = String(value ?? '—');
    }
  }
  function draw(canvas, first, second) {
    const ctx = canvas.getContext('2d'), width = canvas.width, height = canvas.height;
    const series = [first, second];
    const all = series.flat().filter(p => p.total_rl_db !== null);
    ctx.fillStyle = '#f8fbfa'; ctx.fillRect(0, 0, width, height);
    if (!all.length) { ctx.fillStyle = '#354951'; ctx.fillText('수신 선박 없음', 25, 50); return; }
    const times = series.flat().map(p => Date.parse(p.at_utc));
    const start = Math.min(...times), end = Math.max(...times);
    const levels = all.map(p => p.total_rl_db);
    const low = Math.floor((Math.min(...levels) - 3) / 5) * 5;
    const high = Math.ceil((Math.max(...levels) + 3) / 5) * 5;
    const x = t => 56 + (Date.parse(t) - start) / Math.max(1, end - start) * (width - 80);
    const y = v => height - 34 - (v - low) / Math.max(1, high - low) * (height - 56);
    ctx.font = '12px Segoe UI, sans-serif';
    for (let i = 0; i <= 3; i++) {
      const level = low + (high - low) * i / 3, yy = y(level);
      ctx.strokeStyle = '#dce8e6'; ctx.beginPath(); ctx.moveTo(56, yy); ctx.lineTo(width - 24, yy); ctx.stroke();
      ctx.fillStyle = '#536971'; ctx.fillText(`${level.toFixed(0)} dB`, 5, yy + 4);
    }
    series.forEach((points, index) => {
      ctx.strokeStyle = index ? '#bb7553' : '#288b7c'; ctx.lineWidth = 3;
      ctx.beginPath(); let started = false;
      for (const point of points) {
        if (point.total_rl_db === null) { started = false; continue; }
        if (started) ctx.lineTo(x(point.at_utc), y(point.total_rl_db));
        else ctx.moveTo(x(point.at_utc), y(point.total_rl_db));
        started = true;
      }
      ctx.stroke();
    });
    ctx.fillStyle = '#536971';
    ctx.fillText(new Date(start).toISOString().slice(11, 16), 56, height - 10);
    ctx.fillText(new Date(end).toISOString().slice(11, 16) + ' UTC', width - 100, height - 10);
  }

  save.addEventListener('click', async () => {
    save.disabled = true; status.textContent = '현재 결과와 WAV를 저장하는 중입니다…';
    try {
      const result = await json(window.SeaSimulator.saveUrl(), { method: 'POST' });
      await refresh(result.id);
      status.textContent = `결과와 WAV를 저장했습니다: ${result.id}. 실험 A 재생 버튼으로 들을 수 있습니다.`;
    } catch (error) { status.textContent = error.message; }
    finally { save.disabled = false; }
  });
  load.addEventListener('click', async () => {
    try {
      const run = await json(detailUrl(a.value));
      window.SeaSimulator.restore(run);
      status.textContent = `${a.value} 기록을 불러왔습니다.${run.has_audio ? ' 실험 A 재생 버튼으로 들을 수 있습니다.' : ''}`;
    } catch (error) { status.textContent = error.message; }
  });
  compare.addEventListener('click', async () => {
    try {
      const [first, second] = await Promise.all([json(detailUrl(a.value)), json(detailUrl(b.value))]);
      output.replaceChildren();
      const table = document.createElement('table');
      row(table, '항목', '실험 A', '실험 B');
      row(table, 'AIS 시각', first.result.at_utc, second.result.at_utc);
      row(table, '반경', `${first.result.radius_km} km`, `${second.result.radius_km} km`);
      row(table, '선박 수', `${first.result.vessel_count}척`, `${second.result.vessel_count}척`);
      row(table, '합성 수신 레벨', first.result.total_rl_db === null ? '수신 없음' : `${first.result.total_rl_db} dB`,
        second.result.total_rl_db === null ? '수신 없음' : `${second.result.total_rl_db} dB`);
      const coord = point => `${point.lat.toFixed(5)}° N, ${Math.abs(point.lon).toFixed(5)}° ${point.lon < 0 ? 'W' : 'E'}`;
      row(table, '청음기', coord(first.result.receiver), coord(second.result.receiver));
      row(table, '주파수', `${first.result.frequency_hz} Hz`, `${second.result.frequency_hz} Hz`);
      output.appendChild(table);
      if (first.result.total_rl_db !== null && second.result.total_rl_db !== null) {
        const delta = document.createElement('p');
        delta.textContent = `합성 수신 레벨 차이(B − A): ${(second.result.total_rl_db - first.result.total_rl_db).toFixed(2)} dB`;
        output.appendChild(delta);
      }
      const legend = document.createElement('p');
      legend.textContent = '시간별 합성 수신 레벨: A 청록색 · B 주황색';
      output.appendChild(legend);
      const canvas = document.createElement('canvas');
      canvas.width = 900; canvas.height = 250;
      canvas.setAttribute('aria-label', '실험 A와 B의 시간별 수신 레벨 비교 그래프');
      output.appendChild(canvas);
      draw(canvas, first.result.series, second.result.series);
      const idsA = new Set(first.result.vessels.map(v => v.mmsi));
      const idsB = new Set(second.result.vessels.map(v => v.mmsi));
      const commonCount = [...idsA].filter(mmsi => idsB.has(mmsi)).length;
      const change = document.createElement('p');
      change.textContent = `공통 선박 ${commonCount}척 · A에만 있는 선박 ${idsA.size - commonCount}척 · B에만 있는 선박 ${idsB.size - commonCount}척`;
      output.appendChild(change);
      const removed = first.result.vessels.filter(v => !idsB.has(v.mmsi)).slice(0, 5);
      if (removed.length) {
        const names = document.createElement('p');
        names.textContent = `A에만 포함된 주요 선박: ${removed.map(v => `${v.vessel_name} (${(v.distance_m / 1000).toFixed(2)} km, RL ${v.rl_db} dB)`).join(' · ')}`;
        output.appendChild(names);
      }
      output.hidden = false;
      status.textContent = '두 청음 기록을 비교했습니다.';
    } catch (error) { status.textContent = error.message; }
  });
  for (const key of ['A', 'B']) {
    const player = players[key];
    player.select.addEventListener('change', updateButtons);
    player.button.addEventListener('click', () => {
      if (!player.audio.paused) {
        player.audio.pause();
        player.audio.currentTime = 0;
        player.status.textContent = '재생을 중지했습니다.';
        return;
      }
      const other = players[key === 'A' ? 'B' : 'A'];
      other.audio.pause();
      if (other.audio.getAttribute('src')) other.audio.currentTime = 0;
      window.SeaSimulator.stopListening();
      player.audio.play().catch(error => {
        player.status.textContent = `WAV를 재생할 수 없습니다: ${error.message}`;
        updatePlayButton(key);
      });
    });
    player.audio.addEventListener('play', () => {
      player.status.textContent = '저장된 WAV를 재생하는 중입니다.';
      updatePlayButton(key);
    });
    player.audio.addEventListener('pause', () => {
      if (player.status.textContent === '저장된 WAV를 재생하는 중입니다.') {
        player.status.textContent = '재생을 중지했습니다.';
      }
      updatePlayButton(key);
    });
    player.audio.addEventListener('ended', () => {
      player.status.textContent = '재생이 끝났습니다.';
      updatePlayButton(key);
    });
    player.audio.addEventListener('error', () => {
      if (player.audio.getAttribute('src')) player.status.textContent = '저장된 WAV를 읽지 못했습니다.';
      updatePlayButton(key);
    });
  }
  window.addEventListener('sim-live-audio-start', () => {
    for (const key of ['A', 'B']) {
      players[key].audio.pause();
      if (players[key].audio.getAttribute('src')) players[key].audio.currentTime = 0;
    }
  });
  window.addEventListener('sim-ready', () => { save.disabled = false; });
  window.addEventListener('sim-run-saved', () => { refresh().catch(() => {}); });
  refresh().catch(error => { status.textContent = error.message; });
})();
