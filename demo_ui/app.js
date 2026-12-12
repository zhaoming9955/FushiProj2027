const el = id => document.getElementById(id);
const form = el('form');
const input = el('text');
const model = el('model');
const projects = {
  classify: ['PROJ 0  /  CLASSIFICATION', '输入题干', '开始分类', '分类结果', '输入一道 408 题目或考点'],
  play: ['PROJ 1  /  CHARACTER MODEL', '对白开头', '续写剧本', '生成的对白', '输入英文对白，留空可从头生成'],
  story: ['PROJ 2  /  MINIGPT', '故事开头', '续写故事', '生成的故事', '用英文写下故事开头'],
};
let config;
let revision = 0;

function drawWave() {
  const ctx = el('wave').getContext('2d');
  ctx.fillStyle = getComputedStyle(document.body).getPropertyValue('--accent');
  for (let line = 0; line < 20; line++) {
    for (let col = 0; col < 88; col++) {
      const phase = col / 11 + line / 10;
      const y = 94 + line * 6 + Math.sin(phase) * 57 + Math.cos(phase * 1.65) * 21;
      ctx.globalAlpha = Math.sin(Math.PI * col / 88) * .65;
      ctx.beginPath();
      ctx.arc(col * 11.4, y, 2.6, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function message(text) {
  el('message').textContent = text;
  el('message').hidden = !text;
  el('meta').textContent = '';
  for (const id of ['classification', 'generation', 'copy']) el(id).hidden = true;
}

function update() {
  revision++;
  el('count').textContent = Array.from(input.value).length + ' 字符';
  el('tempValue').textContent = el('temperature').value;
  el('weight').textContent = '权重文件  ·  ' + config.models[model.value];
  for (const [i, button] of Array.from(el('examples').children).entries()) {
    button.classList.toggle('active', input.value === config.examples[i]);
  }
  el('error').hidden = true;
  message('点击「' + projects[config.kind][2] + '」查看结果');
}

function showScores(data) {
  const ranked = Object.entries(data.scores).sort((a,b) => b[1] - a[1]);
  const percent = value => (100 * value).toFixed(2) + '%';
  el('winner').textContent = ranked[0][0];
  el('confidence').textContent = percent(ranked[0][1]);
  el('scores').replaceChildren();
  for (const [label, probability] of ranked) {
    const row = document.createElement('div');
    row.className = 'score';
    row.innerHTML = '<div class="row"><span></span><b></b></div><div class="track"><div></div></div>';
    row.querySelector('span').textContent = label;
    row.querySelector('b').textContent = percent(probability);
    row.querySelector('.track div').style.width = probability * 100 + '%';
    el('scores').append(row);
  }
  el('classification').hidden = false;
  el('meta').textContent = model.value + '  ·  ' +
    (input.value.trim().length > data.limit ? '仅使用前 ' + data.limit + ' 个字符' : '已读取 ' + data.used + ' 个字符');
}

function showText(data) {
  el('prefix').textContent = input.value;
  el('suffix').textContent = data.suffix;
  el('generation').hidden = false;
  el('copy').hidden = false;
  el('copy').textContent = '复制全文';
  const notes = [];
  if (!data.suffix) notes.push('模型直接输出了结束符，试试换个开头或种子');
  if (config.kind === 'play') {
    notes.push('上下文 ' + data.window + ' 字符', data.ended ? '自然结束' : '达到长度上限');
    if (data.unknown) notes.push(data.unknown + ' 个输入字符按 <UNK> 处理');
  } else {
    notes.push(data.device.toUpperCase(), data.count + ' tokens', data.seconds + ' 秒',
      'KV Cache ' + (el('cache').checked ? '开启' : '关闭'));
    if (data.inputTokens > data.window) notes.push('提示词仅取末尾 ' + data.window + ' 个 token');
  }
  el('meta').textContent = notes.join('  ·  ');
}

function showError(text) {
  el('error').textContent = text;
  el('error').hidden = false;
}

async function run(event) {
  event?.preventDefault();
  if (!input.value.trim() && config.kind !== 'play') {
    showError('请先输入内容或选择一个示例。');
    input.focus();
    return;
  }
  const current = revision;
  const params = {model: model.value, text: input.value,
    temperature: el('temperature').valueAsNumber, seed: el('seed').valueAsNumber,
    length: el('length').valueAsNumber, strategy: el('strategy').value, cache: el('cache').checked};
  el('error').hidden = true;
  el('submit').disabled = true;
  el('result').setAttribute('aria-busy', 'true');
  message('模型推理中…');
  try {
    const response = await fetch('/predict', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(params),
    });
    const data = await response.json();
    if (current !== revision) return;
    if (!response.ok) {
      message('请检查输入或权重后重试');
      showError(data.error);
      return;
    }
    message('');
    if (config.kind === 'classify') showScores(data);
    else showText(data);
    if (event && window.innerWidth <= 850) el('result').scrollIntoView({block:'nearest'});
  } catch {
    if (current === revision) message('未能读取结果，请检查本地服务后重试。');
  } finally {
    el('submit').disabled = false;
    el('result').setAttribute('aria-busy', 'false');
  }
}

function setup() {
  const kind = config.kind;
  document.body.className = kind;
  document.title = config.title + ' · 临岸学社';
  el('title').textContent = config.title;
  drawWave();
  const [category, label, action, output, placeholder] = projects[kind];
  el('category').textContent = category;
  el('inputLabel').textContent = label;
  el('submit').textContent = action;
  el('resultTitle').textContent = output;
  input.placeholder = placeholder;
  for (const key of Object.keys(config.models)) model.add(new Option(key, key));
  if (!model.length) {
    el('status').textContent = '等待训练';
    showError(config.setup);
    return;
  }
  el('status').textContent = '本地推理';
  el('status').className = 'ready';
  el('panels').hidden = false;
  el('options').hidden = kind === 'classify';
  el('storyOptions').hidden = kind !== 'story';
  el('heat').hidden = kind !== 'play';
  el('lengthLabel').textContent = kind === 'play' ? '最多字符' : '最多 token';
  el('length').max = kind === 'play' ? 300 : 220;
  for (const strategy of config.strategies || []) el('strategy').add(new Option(strategy, strategy));
  if (kind === 'story') {
    el('strategy').value = 'Top-K';
    el('length').value = '75';
  }
  for (const sample of config.examples) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = sample;
    button.onclick = () => {
      input.value = sample;
      update();
      input.focus();
    };
    el('examples').append(button);
  }
  el('clear').onclick = () => {
    input.value = '';
    update();
    input.focus();
  };
  el('copy').onclick = async () => {
    try {
      await navigator.clipboard.writeText(el('paper').textContent);
      el('copy').textContent = '已复制';
    } catch {
      el('copy').textContent = '请选中文本复制';
    }
  };
  form.addEventListener('input', update);
  form.addEventListener('submit', run);
  input.value = config.examples[0];
  update();
  run();
}

fetch('/config').then(r => r.json()).then(settings => {
  config = settings;
  setup();
}).catch(() => showError('无法读取项目配置，请重启本地服务后刷新。'));
