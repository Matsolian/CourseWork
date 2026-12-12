/* Просмотр реального validation без обучения, аугментаций и внешних библиотек. */
(() => {
  const byId = id => document.getElementById(id);
  const form = byId('sr-preview-form');
  const classSelect = byId('sr-preview-class');
  const indexInput = byId('sr-preview-index');
  const status = byId('sr-preview-status');
  const previous = byId('sr-preview-prev');
  const next = byId('sr-preview-next');
  let loaded = false;
  let busy = false;
  let current = null;

  function showImage(suffix, encoded, filename) {
    const image = byId(`sr-preview-${suffix}`);
    const download = byId(`sr-preview-download-${suffix}`);
    image.hidden = !encoded;
    download.hidden = !encoded;
    if (!encoded) {
      image.removeAttribute('src');
      download.removeAttribute('href');
      return;
    }
    const url = `data:image/png;base64,${encoded}`;
    image.src = url;
    download.href = url;
    download.download = filename;
  }

  async function loadExample() {
    if (busy || !form.reportValidity()) return;
    busy = true;
    loaded = true;
    [classSelect, indexInput, byId('sr-preview-show'), previous, next].forEach(item => { item.disabled = true; });
    status.textContent = 'Загрузка настоящего примера и обработка SR…';
    // Не оставляем предыдущую картинку под новым выбранным классом при ошибке.
    byId('sr-preview-result').hidden = true;
    current = null;
    try {
      const query = new URLSearchParams({class_id: classSelect.value, index: String(Number(indexInput.value) - 1)});
      const response = await fetch(`/sr/example?${query}`, {cache: 'no-store'});
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Не удалось открыть пример');
      current = data;
      classSelect.replaceChildren(...data.classes.map(item => new Option(item.name, String(item.id))));
      classSelect.value = String(data.class_id);
      indexInput.value = data.index + 1;
      indexInput.max = data.total;
      const name = `cifar10_val_${data.dataset_index}`;
      showImage('original', data.image, `${name}_original.png`);
      showImage('bicubic', data.bicubic_image, `${name}_bicubic_x4.png`);
      showImage('enhanced', data.enhanced_image, `${name}_sr_x4.png`);
      let info = `${data.class_name} · пример ${data.index + 1} из ${data.total} · CIFAR-10 validation · индекс датасета ${data.dataset_index}`;
      if (data.enhanced_image) info += ` · ${data.sr_model} · SR: ${data.sr_seconds.toFixed(3)} с`;
      byId('sr-preview-info').textContent = info;
      byId('sr-preview-result').hidden = false;
      status.textContent = data.enhanced_image ? '' : `Оригинал и bicubic доступны. SR недоступна: ${data.sr_detail}`;
    } catch (error) {
      status.textContent = error.message;
    } finally {
      busy = false;
      [classSelect, indexInput, byId('sr-preview-show')].forEach(item => { item.disabled = false; });
      previous.disabled = !current || current.index === 0;
      next.disabled = !current || current.index + 1 >= current.total;
    }
  }

  form.addEventListener('submit', event => { event.preventDefault(); loadExample(); });
  classSelect.addEventListener('change', () => { indexInput.value = 1; loadExample(); });
  previous.addEventListener('click', () => { indexInput.value = Number(indexInput.value) - 1; loadExample(); });
  next.addEventListener('click', () => { indexInput.value = Number(indexInput.value) + 1; loadExample(); });
  window.addEventListener('sr-preview-open', () => { if (!loaded) loadExample(); });
})();
