// All pages use the same primary navigation and current-page indicator.
const here = new URL(location.href);
const root = new URL('../', import.meta.url);
const links = [
  ['工作總覽', './', '⌂','開始'],
  ['分析交易資料', 'explore/analyze/', '↗','查核交易'],
  ['查交易往來', 'explore/', '⌘'],
  ['我的查核紀錄','explore/overview/?mode=notes','☷'],
  ['模型表現', 'explore/overview/', '▥','驗證模型'],
  ['誤判案例','explore/overview/?mode=errors','◇'],
  ['研究過程', 'explore/lab/', '≡','研究'],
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
const downloadLink = document.createElement('a');
downloadLink.href = new URL('website-source.zip', root).href;
downloadLink.setAttribute('download', '');
downloadLink.textContent = '下載網站原始碼';
nav.append(downloadLink);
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
    background.style.setProperty('--ledger-x', x + 'px');
    background.style.setProperty('--ledger-y', y + 'px');
  });
});
document.documentElement.addEventListener('pointerleave', () => {
  cancelAnimationFrame(frame);
  background.style.removeProperty('--ledger-x');
  background.style.removeProperty('--ledger-y');
});


const workspace = document.querySelector('#workspace');
const views = new Map();
function routeKey(url) {
  const path = normalized(url.pathname);
  const mode = url.searchParams.get('mode');
  return path === '/explore/overview' && ['errors','notes'].includes(mode) ? path+'?mode='+mode : path;
}
const routes = new Map(links.map(([name, path]) => [routeKey(new URL(path, root)), name]));
let active;
function showView(href, remember = true) {
  const url = new URL(href, location.href);
  const key = normalized(url.pathname);
  const name = routes.get(routeKey(url));
  if (!name || url.origin !== location.origin) return false;
  url.searchParams.delete('ui');
  const detailed = url.search || url.hash;
  const cacheKey = key === '/explore/analyze' && url.searchParams.get('demo') === '1' ? key + ':demo' : routeKey(url);
  let pane = views.get(cacheKey);
  if (!pane || (detailed && pane.dataset.request !== url.href)) {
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
  if (remember && active !== pane) history.pushState({workView:url.href}, '', root.href);
  if (active && active !== pane) active.hidden = true;
  pane.hidden = false;
  active = pane;
  for (const anchor of document.querySelectorAll('.site-header nav a,.workspace-drawer nav a')) {
    if (routeKey(new URL(anchor.href)) === routeKey(url)) anchor.setAttribute('aria-current','page');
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
// A fresh visit or reload always starts from the URL (the root shows 工作總覽), not the last page viewed.
const initial = location.href;
history.replaceState({workView:initial}, '', root.href);
showView(initial, false);
window.addEventListener('popstate', event => showView(event.state?.workView || location.href, false));
