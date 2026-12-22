const el = id => document.getElementById(id);
let generation = 0;
async function get(url) {
  const response = await fetch(url);
  if (!response.ok) throw Error(await response.text());
  return response.json();
}
function fail(error) { el('status').textContent = error.message; }
async function detail() {
  const id = ++generation;
  el('frames').replaceChildren();
  el('record').textContent = el('prompt').textContent = '';
  if (!el('item').value) { el('status').textContent = 'No questions'; return; }
  el('status').textContent = 'Retrieving evidence…';
  const q = new URLSearchParams({eval_id: el('run').value, qid: el('item').value});
  const data = await get('/api/question?' + q);
  if (id !== generation) return;
  el('record').textContent = JSON.stringify(data.detail, null, 2);
  el('prompt').textContent = data.evidence.prompt;
  el('status').textContent = 'Recomputed evidence · frame selection can differ from the recorded run';
  for (const url of data.evidence.frame_urls) {
    const image = new Image();
    image.loading = 'lazy';
    image.src = url;
    el('frames').append(image);
  }
}
async function list() {
  const id = ++generation;
  if (!el('run').value) { el('status').textContent = 'No evaluations with details found'; return; }
  const key = el('run').value.split('/').map(encodeURIComponent).join('/');
  const data = await get('/api/evals/' + key + '?wrong_only=' + el('wrong').checked);
  if (id !== generation) return;
  el('item').replaceChildren(...data.details.map(d => new Option(d.qid+' · '+d.question,d.qid)));
  await detail();
}
el('item').onchange = () => detail().catch(fail);
el('wrong').onchange = el('run').onchange = () => list().catch(fail);
get('/api/evals').then(data => {
  el('run').replaceChildren(...data.evals.map(r => new Option(r.id,r.id)));
  return list();
}).catch(fail);
