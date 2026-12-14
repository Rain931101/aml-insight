import {routeKey, publicUrl, paneKey} from './workflow.mjs';
// All pages use the same primary navigation and current-page indicator.
const here = new URL(location.href);
const root = new URL('../', import.meta.url);
// Tool pages first; research pages are grouped as evidence for the model.
const links = [
  ['首頁', './', '⌂','查核工具'],
  ['開始分析', 'explore/analyze/', '↗'],
  ['查核紀錄','explore/overview/?mode=notes','☷'],
  ['模型準確度', 'explore/overview/', '▥','模型說明'],
  ['誤判案例','explore/overview/?mode=errors','◇'],
  ['案例往來圖', 'explore/', '⌘'],
  ['研究過程', 'explore/lab/', '≡'],
];

function normalized(path) {
  return path.replace(/index\.html$/, '').replace(/\/$/, '');
}

const header = document.createElement('header');
header.className = 'site-header';
const bar = document.createElement('div');
bar.className = 'site-bar';
const brand = document.createElement('a');
brand.className = 'site-brand';
function workspaceUrl(path) {
  const url = new URL(path, root);
  return url.href;
}
brand.href = workspaceUrl('./');
brand.textContent = 'AML Insight';
const nav = document.createElement('nav');
nav.setAttribute('aria-label', '全站導覽');
for (const [label, href, symbol, group] of links) {
  if(group){
    const heading=document.createElement('span');heading.className='nav-group';heading.textContent=group;nav.append(heading);
  }
  const item = document.createElement('a');
  item.href = workspaceUrl(href);
  const icon = document.createElement('span');
  icon.setAttribute('aria-hidden', 'true');
  icon.className = 'nav-symbol';
  icon.textContent = symbol;
  item.append(icon, label);
  if (normalized(new URL(item.href).pathname) === normalized(here.pathname)) {
    item.setAttribute('aria-current', 'page');
  }
  nav.append(item);
}
const sourceLink = document.createElement('a');
sourceLink.href = 'https://github.com/Rain931101/aml-insight';
sourceLink.target = '_blank';
sourceLink.rel = 'noopener noreferrer';
sourceLink.textContent = 'GitHub 研究原始碼 ↗';
nav.append(sourceLink);

// One glossary for the whole site, so every page uses the same words.
const glossaryTerms = [
  ['有標記／未標記', 'AMLSim 合成資料本身給的答案（isFraud = 1／0）。這是模擬資料的設定，不是真實犯罪判決。'],
  ['模型分數', '模型輸出 0 到 1 的分數，越高代表越像有標記帳戶。分數不是犯罪機率。'],
  ['門檻', '在驗證組決定、之後不再調整的分數線。每個模型、資料設定與 seed 各有自己的門檻（例如 GraphSAGE 主要結果 S2 seed 0 為 0.69710），頁面上顯示的是目前選擇的門檻；延伸研究（2026-11-23）為 0.70374。'],
  ['提示／未提示', '分數達到門檻稱為「提示」，代表模型建議優先查核，不代表判定有罪。'],
  ['查核優先度', '高：兩個模型都提示；中：只有一個模型提示；低：都沒有提示。同級再依兩個模型名次的平均排序。'],
  ['誤報', '模型提示了，但帳戶未標記。'],
  ['漏掉', '帳戶有標記，但模型沒有提示。'],
  ['召回率', '所有有標記帳戶中，模型找到幾成。'],
  ['精確率', '模型提示的帳戶中，幾成真的有標記。'],
  ['AP（平均精確度）', '把帳戶依分數排序後，綜合各名次精確率的分數，越接近 1 越好；全部亂猜約等於有標記比例（約 0.09）。'],
  ['GraphSAGE（往來網絡模型）', '圖神經網路，除了帳戶自己的特徵，也看它和誰有交易往來。'],
  ['XGBoost（交易行為模型）', '梯度提升樹，只看由交易彙整出的帳戶特徵，不直接使用圖神經網路傳遞鄰居訊息；彙整特徵仍包含往來對象數等結構資訊。'],
  ['規則式（對照組）', '用固定規則打分數的簡單方法，作為比較基準。'],
  ['S1／S2', 'S1 使用完整特徵；S2 拿掉金額相關特徵，檢查模型是否只靠金額判斷。主結果採 S2。'],
  ['訓練組／驗證組／測試組', '依 60/20/20 切分帳戶。模型用訓練組學習、用驗證組選設定，測試組只評估一次。'],
  ['seed（隨機種子）', '控制切分與訓練隨機性的編號。主要結果用 5 個 seed 重複，報告平均與標準差。'],
  ['主要結果／延伸研究', '主要結果是 2026-11-16 封存的正式結果，測試組只評估一次；延伸研究是 2026-11-23 之後的追加實驗，不取代主要結果。「模型準確度」與「誤判案例」的資料都來自主要結果。研究報告與原始檔中分別稱為「E1 定稿」與「探索性補強」。'],
];
// 名詞小幫手：固定在每頁右下角的按鈕，點開後在按鈕上方顯示可搜尋的名詞清單；捲動頁面時位置不變。
const helperButton = document.createElement('button');
helperButton.type = 'button';
helperButton.className = 'helper-fab';
helperButton.setAttribute('aria-label', '名詞小幫手');
helperButton.setAttribute('aria-controls', 'helper-panel');
helperButton.setAttribute('aria-expanded', 'false');
helperButton.innerHTML = '<span class="helper-fab-icon" aria-hidden="true">?</span>';
const glossary = document.createElement('dialog');
glossary.className = 'helper-panel';
glossary.id = 'helper-panel';
glossary.setAttribute('aria-labelledby', 'glossary-title');
const glossaryHead = document.createElement('div');
glossaryHead.className = 'helper-head';
const glossaryTitle = document.createElement('h2');
glossaryTitle.id = 'glossary-title';
glossaryTitle.textContent = '名詞小幫手';
const glossaryClose = document.createElement('button');
glossaryClose.type = 'button';
glossaryClose.className = 'helper-close';
glossaryClose.setAttribute('aria-label', '關閉名詞小幫手');
glossaryClose.textContent = '×';
glossaryClose.onclick = () => glossary.close();
glossaryHead.append(glossaryTitle, glossaryClose);
const glossarySearch = document.createElement('input');
glossarySearch.type = 'search';
glossarySearch.className = 'helper-search';
glossarySearch.placeholder = '搜尋名詞，例如：門檻、召回率';
glossarySearch.setAttribute('aria-label', '搜尋名詞');
const glossaryList = document.createElement('dl');
glossaryList.className = 'helper-list';
const glossaryRows = [];
for (const [term, meaning] of glossaryTerms) {
  const dt = document.createElement('dt');
  dt.textContent = term;
  const dd = document.createElement('dd');
  dd.textContent = meaning;
  glossaryList.append(dt, dd);
  glossaryRows.push([term + meaning, dt, dd]);
}
const glossaryEmpty = document.createElement('p');
glossaryEmpty.className = 'helper-empty';
glossaryEmpty.textContent = '找不到相符的名詞，請換個關鍵字。';
glossaryEmpty.hidden = true;
const glossaryCount = document.createElement('p');
glossaryCount.className = 'helper-count';
glossaryCount.setAttribute('role', 'status');
function filterGlossary() {
  const q = glossarySearch.value.trim().toLowerCase();
  let shown = 0;
  for (const [text, dt, dd] of glossaryRows) {
    const match = !q || text.toLowerCase().includes(q);
    dt.hidden = dd.hidden = !match;
    if (match) shown++;
  }
  glossaryEmpty.hidden = shown > 0;
  glossaryCount.textContent = q ? `找到 ${shown} 個名詞` : `共 ${glossaryRows.length} 個名詞`;
}
glossarySearch.addEventListener('input', filterGlossary);
filterGlossary();
glossary.append(glossaryHead, glossarySearch, glossaryCount, glossaryList, glossaryEmpty);
// 滑鼠移到問號上（或用鍵盤移到按鈕）時，在按鈕左邊跳出「需要幫忙嗎？」對話泡泡。
const helperTip = document.createElement('div');
helperTip.className = 'helper-tip';
helperTip.setAttribute('aria-hidden', 'true');
helperTip.textContent = '需要幫忙嗎？';
document.body.append(glossary, helperButton, helperTip);
helperButton.addEventListener('pointerleave', () => helperButton.classList.remove('tip-quiet'));
helperButton.addEventListener('blur', () => helperButton.classList.remove('tip-quiet'));
function openHelper() {
  glossary.show();
  helperButton.setAttribute('aria-expanded', 'true');
  glossarySearch.focus();
}
helperButton.onclick = () => glossary.open ? glossary.close() : openHelper();
glossary.addEventListener('close', () => {
  helperButton.setAttribute('aria-expanded', 'false');
  // 剛用完小幫手、焦點回到按鈕時先不跳「需要幫忙嗎？」，等滑鼠離開或焦點移走再恢復。
  helperButton.classList.add('tip-quiet');
  if (glossary.contains(document.activeElement) || document.activeElement === document.body) helperButton.focus();
});
glossary.addEventListener('keydown', event => {
  if (event.key === 'Escape') { event.preventDefault(); glossary.close(); }
});
// 舊的 #glossary 連結（若有）也改為打開小幫手。
document.addEventListener('click', event => {
  const opener = event.target.closest('[data-glossary],a[href="#glossary"]');
  if (!opener) return;
  event.preventDefault();
  if (opener.closest('.workspace-drawer')?.open) opener.closest('.workspace-drawer').close();
  openHelper();
});
const menu = document.createElement('button');
menu.type = 'button';
menu.className = 'workspace-menu';
menu.textContent = '☰　選單';
const drawer = document.createElement('dialog');
drawer.className = 'workspace-drawer';
drawer.id = 'workspace-drawer';
drawer.setAttribute('aria-label', '工作選單');
menu.setAttribute('aria-controls', drawer.id);
menu.setAttribute('aria-expanded', 'false');
const close = document.createElement('button');
close.type = 'button';
close.textContent = '關閉選單 ×';
const title = document.createElement('p');
title.className = 'workspace-label';
title.textContent = '工作選單';
drawer.append(close, nav.cloneNode(true));
bar.append(menu, brand, title, nav);
header.append(bar);
document.body.prepend(header, drawer);
menu.onclick = () => {
  drawer.showModal();
  menu.setAttribute('aria-expanded', 'true');
};
close.onclick = () => drawer.close();
drawer.onclose = () => menu.setAttribute('aria-expanded', 'false');
matchMedia('(min-width: 760px)').addEventListener('change', event => {
  if (event.matches && drawer.open) drawer.close();
});

const video = document.querySelector('#flow-video');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
function syncPlayback() {
  if (!video) return;
  if (reducedMotion.matches || document.hidden) video.pause();
  else video.play().catch(() => {});
}
reducedMotion.addEventListener('change', syncPlayback);
document.addEventListener('visibilitychange', syncPlayback);
syncPlayback();

const background = document.querySelector('.flow-media');
let frame = 0;
document.addEventListener('pointermove', event => {
  if (event.pointerType !== 'mouse' || reducedMotion.matches) return;
  const x = (event.clientX / window.innerWidth - .5) * 24;
  const y = (event.clientY / window.innerHeight - .5) * 18;
  cancelAnimationFrame(frame);
  frame = requestAnimationFrame(() => {
    background?.style.setProperty('--ledger-x', x + 'px');
    background?.style.setProperty('--ledger-y', y + 'px');
  });
});
document.documentElement.addEventListener('pointerleave', () => {
  cancelAnimationFrame(frame);
  background?.style.removeProperty('--ledger-x');
  background?.style.removeProperty('--ledger-y');
});


const workspace = document.querySelector('#workspace');
const views = new Map();
const routes = new Map(links.map(([name, path]) => [routeKey(new URL(path, root)), name]));
let active;
function showView(href, remember = true) {
  const url = publicUrl(new URL(href, location.href));
  const key = normalized(url.pathname);
  const name = routes.get(routeKey(url));
  if (!name || url.origin !== location.origin) return false;
  url.searchParams.delete('ui');
  const detailed = url.search || url.hash;
  const cacheKey = paneKey(url);
  let pane = views.get(cacheKey);
  if (!pane || (key !== '/explore/analyze' && detailed && pane.dataset.request !== url.href)) {
    const next = document.createElement('iframe');
    next.title = name;
    next.dataset.request = url.href;
    next.hidden = true;
    const documentUrl = new URL('view.html', new URL(key + '/', location.origin));
    documentUrl.search = url.search;
    documentUrl.hash = url.hash;
    next.src = documentUrl.href;
    next.addEventListener('load', () => {
      const doc = next.contentDocument;
      if (!doc) return;
      doc.addEventListener('click', follow);
      // Keep deep links made inside a view (account, stage, seed) in the browser address bar.
      const child = next.contentWindow;
      for (const method of ['pushState', 'replaceState']) {
        const original = child.history[method].bind(child.history);
        child.history[method] = (...args) => {
          const value = original(...args);
          const current = publicUrl(new URL(child.location.href));
          next.dataset.request = current.href;
          if (active === next) history.replaceState({workView:current.href}, '', current);
          return value;
        };
      }
      const current = publicUrl(new URL(child.location.href));
      next.dataset.request = current.href;
      if (active === next) history.replaceState({workView:current.href}, '', current);

      doc.addEventListener('submit', event => {
        const form = event.target;
        if (event.defaultPrevented || !form.hasAttribute('action') || form.method !== 'get') return;
        const target = new URL(form.action);
        target.search = new URLSearchParams(new FormData(form));
        if (showView(target)) event.preventDefault();
      });
    });
    workspace.append(next);
    pane?.remove();
    pane = next;
    views.set(cacheKey, pane);
  }
  const currentUrl = pane.dataset.request ? publicUrl(new URL(pane.dataset.request)) : url;
  if (remember && (active !== pane || location.href !== currentUrl.href)) history.pushState({workView:currentUrl.href}, '', currentUrl);
  if (active && active !== pane) active.hidden = true;
  pane.hidden = false;
  active = pane;
  for (const anchor of document.querySelectorAll('.site-header nav a:not([data-glossary]),.workspace-drawer nav a:not([data-glossary])')) {
    if (routes.has(routeKey(new URL(anchor.href))) && routeKey(new URL(anchor.href)) === routeKey(url)) anchor.setAttribute('aria-current','page');
    else anchor.removeAttribute('aria-current');
  }
  if (drawer.open) drawer.close();
  document.title = name + ' · AML Insight';
  return true;
}
function follow(event) {
  const anchor = event.target.closest('a[href]');
  if (!anchor || event.defaultPrevented || event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || anchor.target || anchor.hasAttribute('download')) return;
  if(anchor.getAttribute('href').startsWith('#')) return;
  if (showView(anchor.href)) event.preventDefault();
}
document.addEventListener('click', follow);
// A fresh visit or reload always starts from the URL (the root shows 首頁), not the last page viewed.
const initial = location.href;
history.replaceState({workView:initial}, '', publicUrl(new URL(initial)));
showView(initial, false);
window.addEventListener('popstate', event => showView(event.state?.workView || location.href, false));
