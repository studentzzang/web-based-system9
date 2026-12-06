(() => {
  'use strict';
  const root = document.getElementById('traffic-root');
  if (!root) return;
  const $ = id => document.getElementById(id);
  const save = $('traffic-save'), load = $('traffic-load'), compare = $('traffic-compare');
  const a = $('traffic-run-a'), b = $('traffic-run-b');
  const status = $('traffic-runs-status'), output = $('traffic-comparison');
  const detailUrl = id => root.dataset.runUrlTemplate.replace('ID_PLACEHOLDER', encodeURIComponent(id));

  async function json(url, options) {
    const response = await fetch(url, options);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || `요청 실패 (${response.status})`);
    return data;
  }
  function updateButtons() {
    load.disabled = !a.value;
    compare.disabled = !a.value || !b.value || a.value === b.value;
  }
  async function refresh(selected) {
    const rows = (await json(root.dataset.runsUrl)).runs;
    for (const select of [a, b]) {
      const prior = select === a && selected ? selected : select.value;
      select.replaceChildren(new Option('기록 선택', ''));
      for (const row of rows) {
        select.add(new Option(`${row.at_utc?.slice(0, 16).replace('T', ' ')} · ${row.vessel_count}척 · ${row.id}`, row.id));
      }
      select.value = prior;
    }
    updateButtons();
    status.textContent = `${rows.length}개 지도 기록을 찾았습니다. 새 traffic 기록만 표시합니다.`;
  }
  function addRow(table, label, left, right) {
    const row = table.insertRow();
    for (const value of [label, left, right]) {
      const cell = row.insertCell(); cell.textContent = String(value ?? '—');
    }
  }

  save.addEventListener('click', async () => {
    save.disabled = true;
    status.textContent = '현재 지도 결과를 저장하는 중입니다…';
    try {
      const result = await json(root.dataset.runsUrl, { method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(window.SeaTraffic.state()) });
      await refresh(result.id);
      status.textContent = `저장했습니다: ${result.id}`;
    } catch (error) { status.textContent = error.message; }
    finally { save.disabled = false; }
  });
  load.addEventListener('click', async () => {
    try {
      const run = await json(detailUrl(a.value));
      window.SeaTraffic.restore(run);
      status.textContent = `${a.value} 기록을 불러왔습니다.`;
    } catch (error) { status.textContent = error.message; }
  });
  compare.addEventListener('click', async () => {
    try {
      const [left, right] = await Promise.all([json(detailUrl(a.value)), json(detailUrl(b.value))]);
      const selected = run => run.result.vessels.find(v => v.mmsi === run.config.selected_mmsi);
      const leftVessel = selected(left), rightVessel = selected(right);
      const selectedLabel = (run, vessel) => {
        const mmsi = run.config.selected_mmsi;
        if (!mmsi) return '없음';
        const name = vessel?.vessel_name || run.result.selected_track?.vessel_name;
        return name ? `${name} (MMSI ${mmsi})` : `MMSI ${mmsi}`;
      };
      output.replaceChildren();
      const table = document.createElement('table');
      addRow(table, '항목', '실험 A', '실험 B');
      addRow(table, 'AIS 시각', left.config.at_utc, right.config.at_utc);
      addRow(table, '선종 필터', left.config.class_filter || '전체', right.config.class_filter || '전체');
      addRow(table, '표시 선박', `${left.result.count}척`, `${right.result.count}척`);
      addRow(table, '선택 선박', selectedLabel(left, leftVessel), selectedLabel(right, rightVessel));
      addRow(table, '선택 항적 위치 기록', left.result.selected_track?.points.length ?? 0,
        right.result.selected_track?.points.length ?? 0);
      const position = vessel => vessel ? `${vessel.lat.toFixed(5)}, ${vessel.lon.toFixed(5)}` : '없음';
      addRow(table, '선택 선박 위치', position(leftVessel), position(rightVessel));
      addRow(table, '선택 선박 속도', leftVessel?.sog_kn === null || !leftVessel ? '없음' : `${leftVessel.sog_kn} kn`,
        rightVessel?.sog_kn === null || !rightVessel ? '없음' : `${rightVessel.sog_kn} kn`);
      addRow(table, '선택 선박 침로', leftVessel?.cog_deg === null || !leftVessel ? '없음' : `${leftVessel.cog_deg}°`,
        rightVessel?.cog_deg === null || !rightVessel ? '없음' : `${rightVessel.cog_deg}°`);
      output.appendChild(table);
      if (left.config.at_utc !== right.config.at_utc || left.config.class_filter !== right.config.class_filter) {
        const caution = document.createElement('p');
        caution.textContent = '시각 또는 선종 필터가 달라 선박 수 차이를 한 조건의 효과로 해석할 수 없습니다.';
        output.appendChild(caution);
      }
      output.hidden = false;
      status.textContent = '두 지도 기록을 비교했습니다.';
    } catch (error) { status.textContent = error.message; }
  });
  a.addEventListener('change', updateButtons);
  b.addEventListener('change', updateButtons);
  window.addEventListener('traffic-ready', () => { save.disabled = false; });
  refresh().catch(error => { status.textContent = error.message; });
})();
