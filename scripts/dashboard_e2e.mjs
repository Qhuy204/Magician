// E2E dashboard trên Chrome headless thật (CDP). Cần `python scripts/dashboard_dev_server.py` (port 8011, pipeline giả) đang chạy.
import { spawn } from 'child_process';
import { createHash, createHmac, randomBytes } from 'crypto';

const BASE = 'http://127.0.0.1:8011', CID = 'dash', SEC = 's3cret', RUN = String(Date.now()).slice(-5);
const sleep = ms => new Promise(r => setTimeout(r, ms));
let fails = 0;
const ok = (c, m) => { console.log((c ? 'PASS ' : 'FAIL ') + m); if (!c) fails++; };

async function api(method, path, body) {
  const b = body === undefined ? '' : JSON.stringify(body);
  const ts = String(Math.floor(Date.now() / 1000)), nn = randomBytes(16).toString('hex');
  const sig = createHmac('sha256', SEC).update([ts, nn, method, path, createHash('sha256').update(b).digest('hex')].join('\n')).digest('hex');
  const r = await fetch(BASE + path, { method, body: b || undefined,
    headers: { 'X-Client-Id': CID, 'X-Timestamp': ts, 'X-Nonce': nn, 'X-Signature': sig, 'Content-Type': 'application/json' } });
  return r.json();
}
const payload = (name, ads) => ({ advertiser_id: '1', campaign: { name, campaign_id: '2' },
  ads: ads.map(([a, st]) => ({ smart_ad_id: a, smart_ad_name: 'Ad ' + a, review_status: st || 'UNAVAILABLE', rejected_video_id: 'v_' + a,
    video_url: `http://127.0.0.1/${a}.mp4`, reasons: [{ category: 'Misleading', detail: 'Hứa hẹn thu nhập' }] })) });

const chrome = spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',
  ['--headless=new', '--remote-debugging-port=9333', '--user-data-dir=D:/cache/tmp/chr_dash', '--autoplay-policy=no-user-gesture-required', 'about:blank'],
  { stdio: 'ignore' });
let ws, id = 0; const pending = new Map();
try {
  let tabs;
  for (let i = 0; i < 40; i++) { try { tabs = await (await fetch('http://127.0.0.1:9333/json/list')).json(); break; } catch { await sleep(250); } }
  ws = new WebSocket(tabs.find(t => t.type === 'page').webSocketDebuggerUrl);
  await new Promise(r => ws.onopen = r);
  ws.onmessage = e => { const m = JSON.parse(e.data); if (m.method==='Page.javascriptDialogOpening') { console.log('     DIALOG:', m.params.type, m.params.message); ws.send(JSON.stringify({id:++id, method:'Page.handleJavaScriptDialog', params:{accept:true}})); } if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } };
  const send = (method, params = {}) => new Promise(r => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
  const ev = async (expr) => { const m = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true });
    if (m.result.exceptionDetails) throw new Error(expr + ' => ' + JSON.stringify(m.result.exceptionDetails.exception?.description)); return m.result.result.value; };
  const waitFor = async (expr, t = 20000) => { const end = Date.now() + t; while (Date.now() < end) { if (await ev(expr)) return true; await sleep(200); } return false; };

  await send('Page.enable');
  // Đồng hồ máy lệch +10 phút + đếm request
  await send('Page.addScriptToEvaluateOnNewDocument', { source: `
    const _now=Date.now.bind(Date); Date.now=()=>_now()+600000;
    window.__reqs=[]; const _f=window.fetch; window.fetch=(u,o)=>{ window.__reqs.push([_now(), String(u)]); return _f(u,o); };
    window.confirm=()=>true;` });
  await send('Page.navigate', { url: BASE + '/ui' });
  await sleep(800);
  await ev(`localStorage.setItem('mg_cid','${CID}'); localStorage.setItem('mg_secret','${SEC}'); location.reload(); 1`);

  const A = (await api('POST', '/jobs', payload('Job A '+RUN, [['ok_a1'], ['partial_a2'], ['ok_a3', 'AVAILABLE']]))).job_id;
  const B = (await api('POST', '/jobs', payload('Job B all fail '+RUN, [['expired_b1'], ['bad_b2']]))).job_id;
  ok(await waitFor(`document.querySelector('#shell').classList.contains('on')`), 'login với đồng hồ lệch 10 phút (sync qua header Date)');
  ok(await waitFor(`document.querySelectorAll('.job-row').length>=2`), 'danh sách job hiện');

  // Stepper trong lúc chạy
  await ev(`document.querySelector('.job-row[data-id="${A}"]').click(); 1`);
  ok(await waitFor(`document.querySelector('#dHead h2')?.textContent==='Job A ${RUN}'`), 'mở chi tiết job A');
  await ev(`document.querySelector('.item[data-aid="ok_a1"] .item-head').click(); 1`);
  ok(await waitFor(`!!document.querySelector('.item[data-aid="ok_a1"] .step.now')`, 8000), 'stepper có bước đang chạy');
  const stepTxt = await ev(`[...document.querySelectorAll('.item[data-aid="ok_a1"] .step')].map(s=>s.className.replace('step','').trim()||'-').join(',')`);
  console.log('     stepper:', stepTxt);
  ok(await ev(`document.querySelector('.item[data-aid="ok_a1"]').classList.contains('open')`), 'item vẫn mở sau refresh');

  // Job B lỗi hết => chip Lỗi trong danh sách
  ok(await waitFor(`document.querySelector('.job-row[data-id="${B}"] .sdot-txt')?.textContent==='Lỗi'`, 30000), 'job lỗi toàn bộ hiện chip "Lỗi" (không phải "Xong")');

  // Video không bị reset khi refresh
  ok(await waitFor(`!!document.querySelector('.item[data-aid="ok_a1"] video')`, 30000), 'video kết quả xuất hiện');
  const src = await ev(`document.querySelector('.item[data-aid="ok_a1"] video').getAttribute('src')`);
  ok(src.startsWith('/files/'), 'src video tương đối: ' + src.slice(0, 40));
  await ev(`{const v=document.querySelector('.item[data-aid="ok_a1"] video'); v.__mark=1; v.muted=true; v.play();} 1`);
  await ev(`document.querySelector('.item[data-aid="partial_a2"] .item-head').click(); 1`);
  ok(await ev(`document.querySelector('.item[data-aid="partial_a2"] .kv a')?.getAttribute('href')`) === '#', 'landing javascript: href = #');
  ok(await ev(`document.querySelector('.item[data-aid="partial_a2"] .reasons')?.textContent.includes('Hứa hẹn')`), 'hiện lý do reject');
  await sleep(17000);
  ok(await ev(`(()=>{const v=document.querySelector('.item[data-aid="ok_a1"] video'); return v.__mark===1 && !v.paused && v.currentTime>10;})()`),
     'video vẫn phát sau 17s auto-refresh: t=' + await ev(`document.querySelector('.item[data-aid="ok_a1"] video').currentTime.toFixed(1)`));

  // Item skipped có giải thích
  await ev(`document.querySelector('.item[data-aid="ok_a3"] .item-head').click(); 1`);
  ok(await ev(`document.querySelector('.item[data-aid="ok_a3"] .note')?.textContent.includes('process_statuses')`), 'item skipped có giải thích');

  // Events đủ
  const nEv = (await api('GET', `/jobs/${A}/events?limit=2000`)).events.length;
  ok(await waitFor(`document.querySelectorAll('#evList .ev').length===${nEv}`, 6000), `nhật ký đủ ${nEv} sự kiện`);

  // Retry item đã xong: force bắt buộc
  await ev(`document.querySelector('.item[data-aid="ok_a1"] [data-act="retry-item"]').click(); 1`);
  ok(await ev(`$('#retryForce').checked && $('#retryForce').disabled`), 'retry item done: force bật sẵn');
  await ev(`$('#btnDoRetry').click(); 1`);
  ok(await waitFor(`$('#toast').textContent.includes('Đã xếp lại 1 item')`), 'retry item -> 1 item: ' + await ev(`$('#toast').textContent`));
  ok(await waitFor(`['Chờ','Đang chạy'].includes(document.querySelector('.item[data-aid="ok_a1"] .item-head .chip').textContent)`, 8000), 'item chạy lại');

  // Cancel item đang chạy
  ok(await waitFor(`!!document.querySelector('.item[data-aid="ok_a1"] [data-act="cancel-item"]')`), 'có nút huỷ item');
  await ev(`document.querySelector('.item[data-aid="ok_a1"] [data-act="cancel-item"]').click(); 1`);
  ok(await waitFor(`document.querySelector('.item[data-aid="ok_a1"] .item-head .chip').textContent==='Đã huỷ'`, 10000), 'huỷ item');

  // Retry job B: prefill link hết hạn
  await ev(`document.querySelector('.job-row[data-id="${B}"]').click(); 1`);
  ok(await waitFor(`document.querySelector('#dHead h2')?.textContent==='Job B all fail ${RUN}'`), 'mở job B');
  ok(await ev(`document.querySelector('#dHead .chip').textContent==='Lỗi'`), 'chip chi tiết job B = Lỗi');
  await ev(`document.querySelector('[data-act="retry-job"]').click(); 1`);
  ok(await ev(`$('#retryUrls').value.includes('expired_b1') && !$('#retryForce').checked`), 'retry job: prefill smart_ad_id hết hạn, force tắt');
  await ev(`$('#retryUrls').value=JSON.stringify({expired_b1:''}); $('#btnDoRetry').click(); 1`);
  ok(await waitFor(`$('#toast').textContent.includes('Đã xếp lại 2 item')`), 'retry job -> 2 item: ' + await ev(`$('#toast').textContent`));

  // Race: click A rồi B liền
  await ev(`document.querySelector('.job-row[data-id="${A}"]').click(); document.querySelector('.job-row[data-id="${B}"]').click(); 1`);
  await sleep(2500);
  ok(await ev(`document.querySelector('#dHead h2')?.textContent==='Job B all fail ${RUN}' && selJob==='${B}'`), 'click nhanh A→B hiện đúng B');

  // Clock: ép offset sai -> api tự đồng bộ lại
  await ev(`clockOffset=0; 1`);
  ok(await ev(`api('GET','/status').then(()=>true,()=>false)`), 'request với timestamp lệch tự retry sau khi sync giờ');

  // Tạo job qua form, bấm 2 lần
  await ev(`$('#btnNewJob').click(); $('#newJobJson').value=${JSON.stringify(JSON.stringify(payload('Job C '+RUN, [['ok_c1']])))}; $('#btnDoNewJob').click(); $('#btnDoNewJob').click(); 1`);
  ok(await waitFor(`document.querySelector('#dHead h2')?.textContent==='Job C ${RUN}'`), 'tạo job C và mở chi tiết');
  await sleep(1000);
  const nC = (await api('GET', '/jobs?limit=200')).jobs.filter(j => j.campaign_name === 'Job C '+RUN).length;
  ok(nC === 1, 'double-click Gửi job chỉ tạo 1 job (' + nC + ')');

  // Search
  await ev(`{const s=$('#jobSearch'); s.value='all fail ${RUN}'; s.dispatchEvent(new Event('input'));} 1`);
  ok(await ev(`document.querySelectorAll('.job-row').length===1`), 'tìm kiếm lọc job');
  await ev(`{const s=$('#jobSearch'); s.value=''; s.dispatchEvent(new Event('input'));} 1`);

  // Duyệt tay item needs_review: approve + revise
  const nrBase = (await api('GET', '/jobs?limit=200')).jobs.reduce((n, j) => n + (j.progress.needs_review || 0), 0);
  const R = (await api('POST', '/jobs', payload('Job R '+RUN, [['review_r1'], ['review_r2']]))).job_id;
  await ev(`filter='review'; renderJobs(); 1`);
  ok(await waitFor(`!!document.querySelector('.job-row[data-id="${R}"]')`, 40000), 'tab Cần duyệt có job R');
  ok(await waitFor(`$('#reviewBadge').textContent==='${nrBase + 2}' && !$('#reviewBadge').hidden`, 30000), 'badge Cần duyệt tăng 2');
  await ev(`document.querySelector('.job-row[data-id="${R}"]').click(); 1`);
  ok(await waitFor(`!!document.querySelector('.item[data-aid="review_r1"].open .review-box video')`), 'item needs_review tự mở, có video + panel duyệt');
  ok(await ev(`document.querySelectorAll('.item[data-aid="review_r1"] .rb-issues li').length===2`), 'hiện 2 vấn đề recheck');
  await ev(`document.querySelector('.item[data-aid="review_r1"] [data-act="approve"]').click(); 1`);
  ok(await waitFor(`document.querySelector('.item[data-aid="review_r1"] .item-head .chip')?.textContent==='Xong'`), 'approve -> Xong');
  ok(await waitFor(`document.querySelector('.item[data-aid="review_r1"] .rev-log')?.textContent.includes('Đã duyệt')`), 'lịch sử: Đã duyệt');
  await ev(`document.querySelector('.item[data-aid="review_r2"] [data-act="revise"]').click(); 1`);
  ok(await ev(`$('#reviewModal')===null && $('#reviseModal').classList.contains('on') && $('#reviseNote').value.includes('still asserts')`), 'modal góp ý điền sẵn vấn đề recheck');
  await ev(`$('#reviseNote').value='Bỏ câu he is online, chỉ nói về caller ID'; $('#btnDoRevise').click(); 1`);
  ok(await waitFor(`$('#toast').textContent.includes('Đã gửi góp ý')`), 'gửi góp ý');
  ok(await waitFor(`document.querySelector('.item[data-aid="review_r2"] .item-head .chip')?.textContent==='Xong'`, 40000), 'revise chạy lại -> Xong (fake pipeline nhận reviewer_notes)');
  ok(await waitFor(`document.querySelector('.item[data-aid="review_r2"] .rev-log')?.textContent.includes('caller ID')`), 'lịch sử: Yêu cầu sửa + note');
  ok(await waitFor(nrBase ? `$('#reviewBadge').textContent==='${nrBase}'` : `$('#reviewBadge').hidden`), 'badge Cần duyệt giảm về mốc cũ');
  await ev(`filter='all'; renderJobs(); 1`);

  // Tốc độ request khi chỉ ngồi xem (không thao tác) trong lúc có job đang chạy, đo 30s
  const P = (await api('POST', '/jobs', payload('Job P '+RUN, Array.from({length: 8}, (_, i) => ['ok_p' + i])))).job_id;
  await ev(`selectJob('${P}'); 1`);
  await sleep(4000);
  const t0 = await ev(`performance.timeOrigin+performance.now()`);
  await sleep(30000);
  const idle = await ev(`(()=>{const c={}; window.__reqs.filter(r=>r[0]>${t0} && !r[1].includes('/files/')).forEach(r=>{const k=r[1].replace(/[0-9a-f]{32}/,'{id}').replace(/[?].*/,''); c[k]=(c[k]||0)+1}); return c})()`);
  const perMin = Object.values(idle).reduce((a, b) => a + b, 0) * 2;
  console.log('     request/phút khi ngồi xem job đang chạy:', perMin, JSON.stringify(idle));
  ok(perMin <= 40, 'request/phút khi ngồi xem <= 40 (giới hạn 60/client)');
  ok(!(await ev(`$('#toast').classList.contains('err') && $('#toast').style.display==='block'`)), 'không có toast lỗi đang hiện: ' + await ev(`$('#toast').textContent`));
} catch (e) { console.error('ERROR', e); fails++; }
finally { try { ws?.close(); } catch {} chrome.kill(); }
console.log(fails ? `${fails} FAIL` : 'ALL PASS');
process.exit(fails ? 1 : 0);
