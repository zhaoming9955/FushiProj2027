const el = id => document.getElementById(id);
const form = el('form');
const input = el('text');
const model = el('model');
const projects = {
  classify: {
    id: 0, title: '408 Classifier', folder: 'proj0-408-classifier',
    intro: '输入一道 408 题干，比较四门科目的预测概率。',
    fields: ['输入题干', '开始分类', '分类结果', '输入一道 408 题目或考点'],
    guide: '四科按固定顺序排列，所有横条都从 0% 到 100%。最高概率代表当前模型的判断，单题概率不能代替测试集准确率。',
  },
  play: {
    id: 1, title: 'Char LM', folder: 'proj1-char-lm',
    intro: '给出一句英文开场白，让字符模型逐字续写剧本。',
    fields: ['对白开头', '生成续文', '生成的对白', '输入英文对白，留空可从头生成'],
    guide: '下划线标记给定的开头，后面是模型逐字符生成的文本。固定开头、长度和种子，改变温度，观察拼写和换行的变化。',
  },
  story: {
    id: 2, title: 'miniGPT', folder: 'proj2-minigpt',
    intro: '从一段英文开头出发，观察采样策略如何改变故事。',
    fields: ['故事开头', '生成故事', '生成的故事', '用英文写下故事开头'],
    guide: '速度按本次生成的 token 数除以生成用时估算，不含权重加载。对比 KV Cache 时请固定设备、权重、开头、长度与解码策略。正式测速请使用项目中的基准脚本。',
  },
};
const repo = 'https://github.com/zhaoming9955/FushiProj2027';
const drawer = el('drawer');
el('menuTheme').append(document.querySelector('header .mood').cloneNode(true));
const themes = document.querySelectorAll('[data-theme]');
function setTheme(value) {
  document.body.dataset.mode = value;
  for (const button of themes) {
    button.setAttribute('aria-pressed', button.dataset.theme === value);
  }
}
for (const button of themes) button.onclick = () => setTheme(button.dataset.theme);
setTheme('0');
el('menu').onclick = () => drawer.showModal();
el('close').onclick = () => drawer.close();
drawer.onclick = event => {
  const bounds = drawer.getBoundingClientRect();
  if (event.target.closest('a') || event.clientX < bounds.left || event.clientX > bounds.right ||
      event.clientY < bounds.top || event.clientY > bounds.bottom) drawer.close();
};
function updateHeader() {
  document.querySelector('header').classList.toggle('fixed', window.scrollY > 54);
}
window.addEventListener('scroll', updateHeader, {passive: true});
updateHeader();

function setupLinks(project) {
  const next = Object.values(projects)[project.id + 1];
  const links = {
    all: repo + '#projects', repo,
    docs: repo + '/blob/main/' + project.folder + '/DEVELOPMENT.md',
    code: repo + '/tree/main/' + project.folder + '/src',
    next: next ? repo + '/tree/main/' + next.folder : repo + '#projects',
  };
  el('next').textContent = next ? '下一项目 · ' + next.title + ' →' : '返回全部项目 →';
  for (const link of document.querySelectorAll('[data-link]')) {
    link.href = links[link.dataset.link];
    link.target = '_blank';
    link.rel = 'noopener';
  }
}

let config;
let mode = 'story';
const question = el('question');
const isQA = () => mode === 'reading' || mode === 'compare';
let revision = 0;

let action;
let requestId = 0;

function message(text) {
  el('message').textContent = text;
  el('message').hidden = !text;
  el('meta').textContent = '';
  for (const id of ['classification', 'generation', 'copy', 'answers']) el(id).hidden = true;
}

function update() {
  revision++;
  el('count').textContent = Array.from(input.value).length + ' 字符';
  el('tempValue').textContent = el('temperature').value;
  el('weight').textContent = isQA() ? '' : '权重文件  ·  ' + config.models[model.value];
  for (const [i, button] of Array.from(el('examples').children).entries()) {
    button.setAttribute('aria-pressed', isQA()
      ? input.value === config.reading.story && question.value === config.reading.questions[i][1]
      : input.value === config.examples[i]);
  }
  el('error').hidden = true;
  message('尚未运行，点击「' + action + '」查看结果。');
}

function showScores(data) {
  // 保留服务端的课程顺序，方便切换题干时逐行对比。
  const scores = Object.entries(data.scores);
  const [winner, confidence] = scores.reduce((best, row) => row[1] > best[1] ? row : best);
  const percent = value => (100 * value).toFixed(2) + '%';
  el('winner').textContent = winner;
  el('confidence').textContent = percent(confidence);
  el('scores').replaceChildren();
  for (const [label, probability] of scores) {
    const row = document.createElement('div');
    row.className = label === winner ? 'score best' : 'score';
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
    notes.push('生成 ' + Array.from(data.suffix).length + ' 字符', '上下文 ' + data.window + ' 字符', data.ended ? '自然结束' : '达到长度上限');
    if (data.unknown) notes.push(data.unknown + ' 个输入字符按 <UNK> 处理');
  } else {
    notes.push(data.device.toUpperCase(), data.count + ' tokens', data.seconds + ' 秒');
    if (data.seconds > 0) notes.push('约 ' + (data.count / data.seconds).toFixed(1) + ' tokens/s');
    notes.push('KV Cache ' + (el('cache').checked ? '开启' : '关闭'));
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
  if (event && el('submit').disabled) return;
  if (!input.value.trim() && config.kind !== 'play') {
    showError('请先输入内容或选择一个示例。');
    input.focus();
    return;
  }
  if (isQA() && !question.value.trim()) {
    showError('请先输入英文问题。');
    question.focus();
    return;
  }
  const current = revision;
  const id = ++requestId;
  const params = {mode, question: question.value, model: model.value, text: input.value,
    temperature: el('temperature').valueAsNumber, seed: el('seed').valueAsNumber,
    length: el('length').valueAsNumber, strategy: el('strategy').value, cache: el('cache').checked};
  el('error').hidden = true;
  el('submit').disabled = true;
  el('submit').textContent = config.kind === 'classify' ? '分类中…' : '生成中…';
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
    else if (isQA()) showAnswers(data);
    else showText(data);
    if (event && window.innerWidth <= 850) el('result').scrollIntoView({block:'nearest'});
  } catch {
    if (current === revision) {
      message('尚未取得结果');
      showError('未能读取结果，请检查本地服务后重试。');
    }
  } finally {
    if (id === requestId) {
      el('submit').disabled = false;
      el('submit').textContent = action;
      el('result').setAttribute('aria-busy', 'false');
    }
  }
}

function setup() {
  const kind = config.kind;
  document.body.className = kind;
  document.title = config.title + ' · 临岸学社';
  const project = projects[kind];
  setupLinks(project);
  el('title').textContent = project.title;
  el('category').textContent = 'Proj ' + project.id;
  el('intro').textContent = project.intro;
  for (const key of Object.keys(config.models)) model.add(new Option(key, key));
  if (!model.length) {
    el('status').textContent = '等待训练';
    el('setup').textContent = config.setup;
    return;
  }
  el('setup').hidden = true;
  el('method').hidden = false;
  el('status').textContent = '本地推理';
  el('status').className = 'ready';
  el('panels').hidden = false;
  el('storyOptions').hidden = kind !== 'story';
  el('heat').hidden = kind !== 'play';
  el('lengthLabel').textContent = kind === 'play' ? '最多字符' : '最多 token';
  el('length').max = kind === 'play' ? 300 : 220;
  for (const strategy of config.strategies || []) el('strategy').add(new Option(strategy, strategy));
  if (kind === 'story') {
    el('strategy').value = 'Top-K';
    el('length').value = '75';
  }
  el('clear').onclick = () => {
    input.value = '';
    if (isQA()) question.value = '';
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
  if (config.reading) {
    el('modes').hidden = false;
    for (const button of el('modes').children) {
      button.onclick = () => { location.hash = button.dataset.mode; };
    }
    window.addEventListener('hashchange', selectMode);
  }
  selectMode();
}

const drafts = {};
function selectMode() {
  const key = () => isQA() ? 'reading' : 'story';
  if (revision) drafts[key()] = [input.value, question.value];
  const hash = location.hash.slice(1);
  mode = config.reading && ['reading','compare'].includes(hash) ? hash : 'story';
  const qa = isQA();
  for (const b of el('modes').children) {
    b.setAttribute('aria-pressed', b.dataset.mode === mode);
  }
  el('qa').hidden = !qa;
  el('modelRow').hidden = qa;
  el('options').hidden = qa || config.kind === 'classify';
  for (const control of el('options').querySelectorAll('input, select')) control.disabled = qa;
  const project = projects[config.kind];
  const [label, submit, output, placeholder] = project.fields;
  el('intro').textContent = !qa ? project.intro : mode === 'compare'
    ? '同一个故事，同一个问题，比较微调前后的回答。'
    : '读两句英文故事，向微调后的模型提问。';
  el('guide').textContent = qa
    ? '问题和故事一起输入模型，参考答案仅用于判分。贪心解码最多生成 8 个 token。示例忽略首尾空白、大小写及末尾的 .!? 后完整匹配。'
    : project.guide;
  el('inputLabel').textContent = qa ? '英文故事' : label;
  action = qa ? (mode === 'compare' ? '对比两个模型' : '回答问题') : submit;
  el('submit').textContent = action;
  el('resultTitle').textContent = qa ? (mode === 'compare' ? '同一道题，两次回答' : '微调后的回答') : output;
  input.placeholder = qa ? '输入两句英文短故事' : placeholder;
  const samples = qa ? config.reading.questions : config.examples;
  const example = i => qa ? [config.reading.story, samples[i][1]] : [samples[i], ''];
  el('examples').replaceChildren();
  samples.forEach((sample, i) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = qa ? sample[0] : sample.trim();
    button.onclick = () => {
      [input.value, question.value] = example(i);
      update();
      input.focus();
    };
    el('examples').append(button);
  });
  [input.value, question.value] = drafts[key()] || example(0);
  update();
  if ((input.value.trim() || config.kind === 'play') && (!qa || question.value.trim())) run();
}

function showAnswers(data) {
  const box = el('answers');
  box.replaceChildren();
  for (const answer of data.answers) {
    const card = document.createElement('div');
    card.className = 'answer';
    card.innerHTML = '<div class="row"><strong></strong><span></span></div><p></p>';
    card.querySelector('strong').textContent = answer.label;
    const badge = card.querySelector('span');
    badge.textContent = answer.correct === null ? '未评分' : answer.correct ? '匹配' : '未匹配';
    badge.className = answer.correct === null ? '' : answer.correct ? 'right' : 'wrong';
    card.querySelector('p').textContent = answer.text || '（直接结束）';
    box.append(card);
  }
  const note = document.createElement('p');
  note.className = 'reference';
  note.textContent = data.reference ? '参考答案  ·  ' + data.reference : '自定义题，请根据故事核对回答。';
  box.append(note);
  box.hidden = false;
  el('weight').textContent = data.answers.map(a => a.weight).join('   →   ');
  el('meta').textContent = '贪心解码  ·  最多 ' + data.limit + ' tokens  ·  SFT 第 ' + data.step + ' 步';
}

fetch('/config').then(r => r.json()).then(settings => {
  config = settings;
  setup();
}).catch(() => {
  el('setup').hidden = false;
  el('setup').textContent = '无法读取项目配置，请重启本地服务后刷新。';
  el('status').textContent = '连接失败';
});
