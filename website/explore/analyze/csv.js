function readCsvRows(text){
  const rows = [];
  let row = [], value = '', quoted = false, closed = false;
  text = text.replace(/^\uFEFF/,'').replace(/\r\n?/g,'\n');
  if (!text.endsWith('\n')) text += '\n';
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c !== '"') value += c;
      else if (text[i+1] === '"') { value += '"'; i++; }
      else { quoted = false; closed = true; }
    } else if (c === ',' || c === '\n') {
      row.push(value); value = ''; closed = false;
      if (c === '\n') { rows.push(row); row = []; }
    } else if (c === '"' && !value && !closed) quoted = true;
    else if (closed || c === '"') throw Error('CSV 引號格式錯誤。');
    else value += c;
  }
  if (quoted || rows.length < 2 || rows.length > 150001) throw Error('請提供 1 至 150,000 筆有效資料。');
  return rows;
}
