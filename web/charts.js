/* Графики без CDN и зависимостей. Сами измерения остаются в history.csv. */
(() => {
  const byId = id => document.getElementById(id);
  const svgNS = 'http://www.w3.org/2000/svg';
  const colors = ['#254fc0', '#b13913', '#197447', '#843bb1', '#98620b', '#067784', '#b52e68'];
  const metricNames = {train_loss: 'train MSE', val_loss: 'validation MSE', lr: 'Learning rate', seconds: 'Накопленное время, с'};
  let experiments = [];
  let warnings = [];
  let loaded = false;
  let selected = new Set();
  let visibleSeries = [];
  let filteredRuns = [];

  const tabs = ['generation', 'training', 'sr-preview'];
  function activateTab(selectedName) {
    tabs.forEach(name => {
      const active = name === selectedName;
      byId(`${name}-panel`).hidden = !active;
      byId(`${name}-tab`).setAttribute('aria-selected', String(active));
      byId(`${name}-tab`).tabIndex = active ? 0 : -1;
    });
    if (selectedName === 'training' && !loaded) loadHistory();
    if (selectedName === 'sr-preview') window.dispatchEvent(new Event('sr-preview-open'));
  }
  tabs.forEach(name => {
    byId(`${name}-tab`).addEventListener('click', () => activateTab(name));
    byId(`${name}-tab`).addEventListener('keydown', event => {
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
      event.preventDefault();
      let index = tabs.indexOf(name);
      if (event.key === 'Home') index = 0;
      else if (event.key === 'End') index = tabs.length - 1;
      else index = (index + (event.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length;
      activateTab(tabs[index]);
      byId(`${tabs[index]}-tab`).focus();
    });
  });

  async function loadHistory() {
    byId('refresh-history').disabled = true;
    byId('chart-status').textContent = 'Загрузка истории…';
    try {
      const response = await fetch('/experiments', {cache: 'no-store'});
      if (!response.ok) throw new Error('Не удалось загрузить историю обучения');
      const data = await response.json();
      experiments = data.experiments;
      warnings = data.warnings;
      if (!loaded) {
        const preferred = experiments.filter(run => ['unet', 'conditional_unet'].includes(run.name));
        selected = new Set((preferred.length ? preferred : experiments.filter(run => !run.smoke)).map(run => run.name));
      }
      loaded = true;
      renderOptions();
    } catch (error) {
      byId('chart-status').textContent = error.message;
    } finally {
      byId('refresh-history').disabled = false;
    }
  }

  function renderOptions() {
    const options = byId('experiment-options');
    options.querySelectorAll('label').forEach(label => label.remove());
    experiments.filter(run => !run.smoke || byId('show-smoke').checked).forEach(run => {
      const label = document.createElement('label');
      const checkbox = document.createElement('input');
      checkbox.type = 'checkbox';
      checkbox.checked = selected.has(run.name);
      checkbox.addEventListener('change', () => {
        if (checkbox.checked) selected.add(run.name); else selected.delete(run.name);
        draw();
      });
      label.append(checkbox, document.createTextNode(` ${run.name}${run.smoke ? ' (smoke)' : ''}`));
      options.append(label);
    });
    draw();
  }

  function svgNode(tag, attributes, text) {
    const node = document.createElementNS(svgNS, tag);
    Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
    if (text !== undefined) node.textContent = text;
    return node;
  }
  const number = value => Number(value).toLocaleString('ru-RU', {maximumSignificantDigits: 5});

  function draw() {
    const svg = byId('training-chart');
    svg.replaceChildren();
    byId('chart-legend').replaceChildren();
    byId('download-chart').disabled = true;
    byId('download-history').disabled = true;
    visibleSeries = [];
    filteredRuns = [];
    const runs = experiments.filter(run => selected.has(run.name) && (!run.smoke || byId('show-smoke').checked));
    renderTable(runs);
    const from = Number(byId('epoch-from').value || 1);
    const to = Number(byId('epoch-to').value || Infinity);
    if (!Number.isInteger(from) || from < 1 || to < from || (to !== Infinity && !Number.isInteger(to))) {
      byId('chart-status').textContent = 'Укажи корректный диапазон эпох: начало ≥ 1, конец ≥ начала.';
      return;
    }
    const metric = byId('chart-metric').value;
    const keys = metric === 'loss' ? ['train_loss', 'val_loss'] : [metric];
    const timeAxis = byId('chart-axis').value === 'time';
    runs.forEach(run => {
      const history = run.history.filter(point => point.epoch >= from && point.epoch <= to);
      if (!history.length) return;
      filteredRuns.push({...run, history});
      const color = colors[experiments.indexOf(run) % colors.length];
      keys.forEach(key => visibleSeries.push({
        name: `${run.name} · ${metricNames[key]}`, color, dashed: key === 'val_loss',
        points: history.map(point => ({x: timeAxis ? point.seconds / 60 : point.epoch, y: point[key], epoch: point.epoch}))
      }));
    });
    if (!visibleSeries.length) {
      byId('chart-status').textContent = experiments.length
        ? 'Выбери эксперименты и диапазон эпох, в котором есть данные.'
        : 'История обучения пока не найдена. Нужны runs/<имя>/history.csv на сервере.';
      if (warnings.length) byId('chart-status').textContent += '\n' + warnings.join('\n');
      return;
    }
    const points = visibleSeries.flatMap(series => series.points);
    let xmin = Math.min(...points.map(point => point.x));
    let xmax = Math.max(...points.map(point => point.x));
    let ymin = Math.min(...points.map(point => point.y));
    let ymax = Math.max(...points.map(point => point.y));
    if (xmax === xmin) { xmin = Math.max(0, xmin - 1); xmax += 1; }
    const padding = (ymax - ymin || Math.abs(ymax) || 1) * 0.07;
    ymin = byId('zero-axis').checked ? 0 : Math.max(0, ymin - padding);
    ymax += padding;
    const left = 105, right = 925, top = 55, bottom = 390;
    const x = value => left + (value - xmin) / (xmax - xmin) * (right - left);
    const y = value => bottom - (value - ymin) / (ymax - ymin) * (bottom - top);
    svg.append(svgNode('rect', {width: 960, height: 460, fill: 'white'}));
    svg.append(svgNode('text', {x: left, y: 27, fill: '#182436', 'font-size': 17}, metric === 'loss' ? 'MSE предсказания шума' : metricNames[metric]));
    for (let i = 0; i <= 5; i++) {
      const valueY = ymin + (ymax - ymin) * i / 5;
      const valueX = xmin + (xmax - xmin) * i / 5;
      svg.append(svgNode('line', {x1: left, x2: right, y1: y(valueY), y2: y(valueY), stroke: '#e0e6ef'}));
      svg.append(svgNode('text', {x: left - 12, y: y(valueY) + 5, 'text-anchor': 'end', fill: '#536174', 'font-size': 13}, number(valueY)));
      svg.append(svgNode('text', {x: x(valueX), y: bottom + 26, 'text-anchor': 'middle', fill: '#536174', 'font-size': 13}, number(valueX)));
    }
    svg.append(svgNode('text', {x: (left + right) / 2, y: 450, 'text-anchor': 'middle', fill: '#182436', 'font-size': 15}, timeAxis ? 'Накопленное время, мин' : 'Эпоха'));
    visibleSeries.forEach(series => {
      const dash = series.dashed ? '7 5' : 'none';
      svg.append(svgNode('polyline', {points: series.points.map(point => `${x(point.x)},${y(point.y)}`).join(' '), fill: 'none', stroke: series.color, 'stroke-width': 2, 'stroke-dasharray': dash}));
      series.points.forEach(point => {
        const dot = svgNode('circle', {cx: x(point.x), cy: y(point.y), r: 3, fill: series.color});
        dot.append(svgNode('title', {}, `${series.name}; эпоха ${point.epoch}; значение ${point.y}; X=${point.x}`));
        svg.append(dot);
      });
      const item = document.createElement('span');
      const swatch = document.createElement('i');
      swatch.style.borderColor = series.color;
      if (series.dashed) swatch.style.borderTopStyle = 'dashed';
      item.append(swatch, document.createTextNode(series.name));
      byId('chart-legend').append(item);
    });
    byId('chart-status').textContent = `${runs.length} экспериментов выбрано · ${filteredRuns.length} с данными в диапазоне · ${visibleSeries.length} кривых`;
    if (warnings.length) byId('chart-status').textContent += '\n' + warnings.join('\n');
    byId('download-chart').disabled = false;
    byId('download-history').disabled = false;
  }

  function renderTable(runs) {
    const table = byId('experiment-summary');
    table.replaceChildren();
    runs.forEach(run => {
      const config = run.config;
      const row = document.createElement('tr');
      const values = [run.name, `${config.model || '—'} / w=${config.width ?? '—'}`,
        config.schedule ?? '—', config.num_classes ? `${config.num_classes} классов` : 'Без условия',
        `${run.last_epoch} / ${config.epochs ?? '—'}`, run.best_epoch, number(run.best_val_loss),
        config.seed ?? '—', config.batch_size ?? '—', number(run.history[run.history.length - 1].seconds / 60)];
      values.forEach(value => {
        const cell = document.createElement('td'); cell.textContent = value; row.append(cell);
      });
      table.append(row);
    });
  }

  function download(content, mime, filename) {
    const url = URL.createObjectURL(new Blob([content], {type: mime}));
    const link = document.createElement('a'); link.href = url; link.download = filename; link.click();
    URL.revokeObjectURL(url);
  }
  byId('refresh-history').addEventListener('click', loadHistory);
  byId('show-smoke').addEventListener('change', renderOptions);
  ['chart-metric', 'chart-axis', 'epoch-from', 'epoch-to', 'zero-axis'].forEach(id => byId(id).addEventListener('change', draw));
  byId('download-chart').addEventListener('click', () => {
    const copy = byId('training-chart').cloneNode(true);
    // Легенда входит в экспортируемый SVG, а не только в HTML-страницу.
    copy.setAttribute('viewBox', `0 0 960 ${480 + visibleSeries.length * 24}`);
    copy.setAttribute('xmlns', svgNS);
    visibleSeries.forEach((series, i) => copy.append(svgNode('text', {x: 105, y: 480 + i * 24, fill: series.color, 'font-size': 14}, `${series.dashed ? '---' : '━━'} ${series.name}`)));
    download(new XMLSerializer().serializeToString(copy), 'image/svg+xml', 'training-chart.svg');
  });
  byId('download-history').addEventListener('click', () => {
    const lines = [['experiment', 'epoch', 'train_loss', 'val_loss', 'lr', 'seconds']];
    filteredRuns.forEach(run => run.history.forEach(point => lines.push([run.name, point.epoch, point.train_loss, point.val_loss, point.lr, point.seconds])));
    const csv = lines.map(row => row.map(value => `"${String(value).replaceAll('"', '""')}"`).join(',')).join('\r\n');
    download('\uFEFF' + csv, 'text/csv;charset=utf-8', 'training-history.csv');
  });
})();
