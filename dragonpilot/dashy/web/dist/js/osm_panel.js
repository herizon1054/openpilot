/* dp - dashy「OSM/E2E」頁：縱向混合模式 (LBM) 旁邊的按鈕跳過來，不列在側邊欄。
 * 這裡做按鈕、返回列和圖資清單（檢查更新、各地區下載 / 刪除）；同一頁的開關與選項由 app.js 照一般設定畫。
 * 手寫的附加檔，不是 dashy-web 建置出來的；只依賴 app.js 的 window.Api、window.tr。重新部署 dist 時要保留這個檔和 index.html 的那一行。
 * 資料來自 GET /api/osm（dashy_server/handlers.py get_osm_api）；設定裡的 dp_osm_maps 那一列只是占位，由這裡換掉。 */
(function () {
  'use strict';
  var tr = function (s) { return window.tr ? window.tr(s) : s; };
  var POLL_MS = 2000;
  var PAGE = 'OSM/E2E';   // 和 dragonpilot/settings 的分類名稱相同
  var box = null;      // 目前頁面上的清單
  var last = '';
  var busy = 0;

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }

  function button(cls, text, enabled, onClick) {
    var b = el('button', 'btn btn-sm ' + cls, text);
    b.disabled = !enabled;
    b.addEventListener('click', onClick);
    return b;
  }

  function row(title, value, btn, description) {
    var r = el('div', 'p-4');
    var line = el('div', 'flex justify-between items-center gap-4');
    line.appendChild(el('p', 'font-medium flex-1 text-base', title));
    var c = el('div', 'flex items-center gap-2');
    c.appendChild(el('span', 'text-sm text-base-content/70', value));
    if (btn) c.appendChild(btn);
    line.appendChild(c);
    r.appendChild(line);
    if (description) r.appendChild(el('p', 'text-sm text-base-content/50 mt-0.5', description));
    return r;
  }

  // 先送出，再重讀；送出期間不讓輪詢把舊值畫回來
  function act(name, body, question) {
    if (question && !window.confirm(question)) return;
    busy++;
    window.Api.callAction(name, body || {}).then(null, showError).then(function () { busy--; refresh(); });
  }

  function showError(e) {
    last = '';
    if (box) box.firstChild.textContent = e.message;
  }

  function refresh() {
    if (!box || !box.isConnected || box.offsetParent === null || busy) return;   // 沒在看這一頁就不問
    var target = box;
    window.Api.get('/api/osm', { retries: 0 }).then(function (d) {
      if (box !== target || busy) return;
      box.firstChild.textContent = d.hint;
      var text = JSON.stringify(d);
      if (text === last) return;
      last = text;
      render(d);
    }, showError);
  }

  function render(d) {
    var list = box.lastChild;
    list.textContent = '';
    list.appendChild(row(tr('GPS Status'), d.gps_text, null,
      tr('Also locates for up to 10 minutes after starting up or parking, and turns the GPS off once located.')));
    list.appendChild(row(tr('Map Update'), d.check_text, button('btn-outline', tr('Check'), d.can_check, function () { act('osm_check'); }),
      tr('Checked automatically once a day. New versions are only installed while parked.')));
    d.regions.forEach(function (r) {
      var del = r.action === 'delete';
      list.appendChild(row(r.name, r.value, button(del ? 'btn-error' : 'btn-outline', r.button, true, function () {
        act('osm_region', { region: r.region, on: r.action === 'download' }, del && tr('Delete the map data of {}?').replace('{}', r.name));
      })));
    });
    list.appendChild(row(tr('Delete All Map Data'), '', button('btn-error', tr('Delete'), true, function () {
      act('osm_delete_all', {}, tr('Delete all map data?'));
    })));
  }

  function navItem(title) {
    return Array.prototype.find.call(document.querySelectorAll('.nav-item'), function (n) {
      var label = n.querySelector('.nav-label');
      return label && label.textContent === title;
    });
  }

  // app.js 的側邊欄項目就是換頁按鈕：藏起來，改由 LBM 旁邊的按鈕去按
  function attachButton() {
    var nav = navItem(PAGE);
    if (nav && nav.style.display !== 'none') nav.style.display = 'none';
    var toggle = document.querySelector('input[data-param="dp_lon_lbm"]');
    if (!toggle || toggle.parentNode.querySelector('.osm-page-btn')) return;
    toggle.parentNode.insertBefore(button('btn-outline osm-page-btn', PAGE, true, function (ev) {
      ev.stopPropagation();   // 整列點下去會切換 LBM
      var n = navItem(PAGE);
      if (n) n.click();
      refresh();
    }), toggle);
  }

  function attach() {
    attachButton();
    var placeholder = document.querySelector('[data-param="dp_osm_maps"]');
    if (!placeholder) return;
    var host = placeholder.parentNode;   // 占位的那一列
    host.className = '';
    host.textContent = '';
    box = el('div');
    box.appendChild(el('p', 'text-sm text-error px-4'));
    var title = el('p', 'text-lg font-semibold px-4', tr('OSM Map'));
    title.style.paddingTop = '1rem';
    box.appendChild(title);
    box.appendChild(el('div', 'divide-y divide-base-content/10'));
    host.appendChild(box);
    var card = host.closest('.card');
    if (card) {
      var bar = el('div', 'flex items-center gap-4 mb-4');
      bar.appendChild(button('btn-ghost', '\u2039 ' + tr('Back'), true, function () { navItem('Longitudinal').click(); }));
      bar.appendChild(el('p', 'text-lg font-semibold', PAGE));
      card.parentNode.insertBefore(bar, card);
    }
    last = '';
    refresh();
  }

  new MutationObserver(attach).observe(document.body, { childList: true, subtree: true });
  setInterval(refresh, POLL_MS);
  document.addEventListener('click', function () { setTimeout(refresh, 50); });   // 切到這一頁時馬上更新
  attach();
})();
