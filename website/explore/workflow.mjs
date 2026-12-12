// Shared route identity: query context belongs in the URL, not in duplicate analysis panes.
export function publicUrl(value){const url=new URL(value.href);url.pathname=url.pathname.replace(/(?:view|index)\.html$/,'');url.searchParams.delete('ui');return url;}
export function routeKey(value){const url=publicUrl(value),path=url.pathname.replace(/\/$/,'');const mode=url.searchParams.get('mode');return path==='/explore/overview'&&['errors','notes'].includes(mode)?path+'?mode='+mode:path;}
export function paneKey(url){return routeKey(url);}
