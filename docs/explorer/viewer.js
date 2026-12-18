"use strict";

const el = id => document.getElementById(id);
const data = JSON.parse(el("payload").textContent);
const gap = "hand_object_min_distance_mm";
const diff = gap + "_reduction";
const pageSize = 10;
let english = false;
let clip = "pudding";
let frame = 3;
let line = "mixed";
let page = 0;
const text = (zh, en) => english ? en : zh;
const signed = n => (n > 0 ? "+" : "") + n.toFixed(2);
const percent = n => (100 * n).toFixed(1) + "%";

// Bounding rectangles in the published figure, not re-rendered trajectories.
// Each parsed/refined pair uses identical extents and the original row offset.
const cases = {
  pudding: {
    id: "008_pudding_box_above_015", frames: [15, 20, 23, 27],
    rgb: [[166,2256,438,585], [760,2256,508,585], [1371,2256,544,585], [1974,2256,595,585]],
    poses: [[133,2846,536,432], [740,2846,536,432], [1330,2846,536,432], [1945,2846,536,432]],
    offset: 552,
  },
  tomato: {
    id: "005_tomato_soup_can_above_010", frames: [58, 63, 66, 70],
    rgb: [[104,309,608,535], [723,403,608,347], [1346,289,599,575], [1961,299,608,556]],
    poses: [[109,869,596,541], [734,869,596,541], [1350,869,596,541], [1980,869,596,541]],
    offset: 544,
  },
};

function showPanel(id, [x, y, w, h], offset = 0) {
  const box = el(id);
  if (!box.firstChild) {
    const slice = document.createElement("div");
    const photo = el("source").cloneNode(false);
    photo.removeAttribute("id");
    photo.hidden = false;
    slice.append(photo);
    box.append(slice);
  }
  // Anchor the crop to the original pixels, not to rounded viewport dimensions.
  const slice = box.firstChild;
  slice.style.aspectRatio = w + " / " + h;
  slice.style.width = Math.min(100, 100 * w / h / 1.19) + "%";
  slice.firstChild.style.width = 2605 / w * 100 + "%";
  slice.firstChild.style.transform = "translate(" + (-100 * x / 2605) + "%," + (-100 * (y+offset) / 3849) + "%)";
  box.setAttribute("aria-label", box.previousElementSibling.querySelector("strong").textContent +
    " · " + cases[clip].id + " · " + cases[clip].frames[frame]);
}

function renderFrame() {
  const selected = cases[clip];
  const row = data.rows.find(r => r.sequence_id === selected.id);
  const F = selected.frames[frame];
  el("frame").textContent = "F" + F;
  el("case-id").textContent = row.sequence_id;
  el("case-gap").textContent = row["before_" + gap].toFixed(2) + " → " +
    row["after_" + gap].toFixed(2) + " mm";
  for (const b of el("clips").children) b.setAttribute("aria-pressed", b.dataset.clip === clip);
  [...el("frames").children].forEach((b, i) => {
    b.textContent = "F" + selected.frames[i];
    b.setAttribute("aria-pressed", i === frame);
  });
  el("prev").disabled = frame === 0;
  el("next").disabled = frame === selected.frames.length - 1;
  showPanel("rgb", selected.rgb[frame]);
  showPanel("parsed", selected.poses[frame]);
  showPanel("optimized", selected.poses[frame], selected.offset);
}

function cell(tr, value, className = "") {
  const td = tr.insertCell();
  td.textContent = value;
  td.className = className;
  return td;
}

function renderDex() {
  const mixed = line === "mixed";
  for (const b of el("lines").children) b.setAttribute("aria-pressed", b.dataset.line === line);
  const items = data.dex.filter(r => r.convention === (mixed ? "mixed-semantics" : "MANO-aligned"));
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  const metrics = ["MPJPE", "ADD-S", text("手部 FD", "Hand FD"), text("物体 FD", "Object FD")];
  for (const name of [text("实验", "Run"), ...metrics.map(key => key + " · mm")]) {
    const th = document.createElement("th");
    th.textContent = name;
    head.append(th);
  }
  const body = table.createTBody();
  items.forEach((item, index) => {
    const tr = body.insertRow();
    cell(tr, index ? item.run : text("解析基线", "Parsed"));
    item.values.forEach((v, j) => {
      const td = cell(tr, v.toFixed(2));
      td.dataset.metric = metrics[j] + " · mm";
      if (index) {
        const delta = document.createElement("span");
        const change = v - items[0].values[j];
        delta.className = change > 0 ? "negative" : "positive";
        delta.textContent = "(" + signed(change) + ")";
        td.append(delta);
      }
    });
  });
  el("dex-table").replaceChildren(table);
  const note = mixed
    ? text("r16b 是 r16 的复跑。r18 只筛选训练集，完整测试集的手部关节误差反而增大。",
           "r16b repeats r16. Filtering the training set alone (r18) increased full-test joint error.")
    : text("r19 的物体误差减小，但手部轨迹 FD 增大。更换标注后，不能拿另一组基线来算提升。",
           "Object error fell in r19, but hand FD rose. A change of hand targets requires its own baseline.");
  el("dex-note").textContent = text("括号为表中数值减本组基线，负值更好。", "Parentheses: displayed value minus its own baseline. Lower is better. ") + note;
}

function state(r) {
  if (r.first_failure_stage) return "failed";
  if (r.valid_frame_ratio === 0) return "empty";
  return r[diff] > 0 ? "smaller" : r[diff] < 0 ? "larger" : "equal";
}

function inGroup(r) {
  return !el("object").value || r.object_name === el("object").value;
}

function renderChart() {
  const rows = data.rows.filter(inGroup).sort((a,b) => a[diff] - b[diff]);
  const rejected = data.failed.filter(inGroup).length;
  const smaller = rows.filter(r => state(r) === "smaller").length;
  const larger = rows.filter(r => state(r) === "larger").length;
  const empty = rows.filter(r => state(r) === "empty").length;
  const median = (rows[Math.floor((rows.length - 1) / 2)][diff] + rows[Math.floor(rows.length / 2)][diff]) / 2;
  el("distribution").textContent = text(
    "完成 " + rows.length + " 条 · 缩小 " + smaller + " · 增大 " + larger + " · 无有效帧 " + empty +
    " · 失败 " + rejected + " · 缩小量中位数 " + median.toFixed(2) + " mm",
    rows.length + " completed · " + smaller + " smaller · " + larger + " larger · " + empty +
    " without paired frames · " + rejected + " failed · median reduction " + median.toFixed(2) + " mm"
  );
  const root = el("chart");
  const width = root.clientWidth;
  if (width <= 40) return;
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("aria-hidden","true");
  root.replaceChildren(svg);
  const h = svg.clientHeight;
  const y = value => 10 + (40 - value) * (h - 20) / 60;
  function mark(tag, attrs) {
    const node = document.createElementNS(svg.namespaceURI, tag);
    for (const [key,val] of Object.entries(attrs)) node.setAttribute(key,val);
    svg.append(node);
    return node;
  }
  for (const tick of [-20,0,20,40]) {
    mark("line", {x1:40, x2:width, y1:y(tick), y2:y(tick), stroke:tick ? "#dfe7e4" : "#758983"});
    mark("text", {x:0,y:y(tick)+4,fill:"#536b66","font-size":12,"font-family":"monospace"}).textContent = tick;
  }
  const step = (width - 40) / rows.length;
  for (const [i,r] of rows.entries()) {
    const value = r[diff];
    const bar = mark("rect", {x:40 + (i+.08)*step, y:y(Math.max(0,value)), width:step*.84,
      height:Math.max(1, Math.abs(y(value)-y(0))), fill:value > 0 ? "#08796b" : value < 0 ? "#bf5426" : "#646e72"});
    const title = document.createElementNS(svg.namespaceURI, "title");
    title.textContent = r.sequence_id + " · " + (state(r) === "empty" ? text("无有效帧", "No paired frames") : signed(value) + " mm");
    bar.append(title);
  }
}

const records = [...data.rows, ...data.failed].sort((a,b) => a.sequence_id.localeCompare(b.sequence_id));

function renderTable() {
  const q = el("search").value.toLowerCase().trim();
  const status = el("status").value;
  const rows = records.filter(r => inGroup(r) && r.sequence_id.toLowerCase().includes(q)
    && (status === "all" || status === state(r)));
  const start = page * pageSize;
  const body = el("rows");
  body.replaceChildren();
  for (const r of rows.slice(start, start + pageSize)) {
    const tr = body.insertRow();
    cell(tr, r.sequence_id);
    if (r.first_failure_stage) {
      cell(tr, text("失败：","Failed: ") + r.first_failure_stage, "failed").colSpan = 4;
      continue;
    }
    cell(tr, percent(r.valid_frame_ratio)).dataset.metric = text("共同有效帧", "Valid frames");
    if (state(r) === "empty") {
      cell(tr, text("无共同有效帧，原表记 0", "No paired frames; exported as 0"),"failed").colSpan = 3;
    } else {
      cell(tr, r["before_" + gap].toFixed(2)).dataset.metric = text("解析 · mm", "Parsed · mm");
      cell(tr, r["after_" + gap].toFixed(2)).dataset.metric = text("优化 · mm", "Refined · mm");
      const delta = cell(tr, signed(r[diff]), r[diff] > 0 ? "positive" : r[diff] < 0 ? "negative" : "");
      delta.dataset.metric = text("缩小量 · mm", "Reduction · mm");
    }
  }
  if (!rows.length) cell(body.insertRow(), text("未找到匹配样本", "No matching records")).colSpan = 5;
  el("range").textContent = (rows.length ? start + 1 : 0) + "–" + Math.min(start + pageSize,rows.length) + " / " + rows.length;
  el("back").disabled = page === 0;
  el("forward").disabled = start + pageSize >= rows.length;
}

function renderLanguage() {
  document.documentElement.lang = english ? "en" : "zh-CN";
  for (const node of document.querySelectorAll("[data-en]")) {
    if (!node.dataset.zh) node.dataset.zh = node.textContent;
    node.textContent = text(node.dataset.zh,node.dataset.en);
  }
  el("language").textContent = text("English","中文");
  el("language").lang = text("en","zh-CN");
  el("search").placeholder = text("搜索样本编号", "Search sequence IDs");
  el("search").setAttribute("aria-label",el("search").placeholder);
  el("object").setAttribute("aria-label",text("物体类别","Object category"));
  el("status").setAttribute("aria-label",text("按结果筛选","Filter rows by outcome"));
  el("prev").setAttribute("aria-label",text("上一个关键帧","Previous keyframe"));
  el("next").setAttribute("aria-label",text("下一个关键帧","Next keyframe"));
  const selected = el("object").value;
  const names = {"003":"饼干盒","005":"番茄汤罐","008":"布丁盒","009":"果冻盒","011":"香蕉","035":"电钻"};
  el("object").replaceChildren(new Option(text("全部物体", "All objects"),""));
  data.groups.forEach(g => {
    const name = g.object_name;
    el("object").add(new Option(text(names[name.slice(0,3)] || name,name.slice(4).replaceAll("_"," ")),name));
  });
  el("object").value = selected;
  const duration = (data.seconds / 60).toFixed(1);
  el("totals").textContent = text(
    records.length + " 条请求中有 " + data.rows.length + " 条完成推理，" + data.failed.length +
    " 条失败。整批耗时 " + duration + " 分钟。完成推理只表示产生了输出。",
    data.rows.length + " of " + records.length + " clips reached inference; " + data.failed.length +
    " failed. Total time: " + duration + " min. This is pipeline completion, not grasp success."
  );
  const coverage = percent(data.proxy.valid_frame_ratio.mean);
  const perfect = data.proxy.valid_frame_ratio_counts.eq_1_0;
  const jerk = data.proxy.metrics.jk_hand_mm.improved_count;
  el("coverage").textContent = text(
    "全批完成推理的样本中，手和物体共同有效的帧占比平均为 " + coverage + "，有 " + perfect +
    " 条全部帧有效。仅 " + jerk + " 条的手部抖动指标下降，整体未呈现稳定改善。",
    "Across all completed clips, mean paired coverage was " + coverage + "; " + perfect +
    " had full coverage. Hand jerk decreased in only " + jerk + " clips, with no consistent improvement."
  );
  renderFrame();
  renderDex();
  renderChart();
  renderTable();
}

for (const i of cases.pudding.frames.keys()) {
  const b = document.createElement("button");
  b.onclick = () => { frame = i; renderFrame(); };
  el("frames").append(b);
}
el("prev").onclick = () => { frame--; renderFrame(); };
el("next").onclick = () => { frame++; renderFrame(); };
el("frames").onkeydown = event => {
  if (!["ArrowLeft","ArrowRight"].includes(event.key)) return;
  const target = el("frames").children[frame + (event.key === "ArrowRight" ? 1 : -1)];
  if (target) {
    target.click();
    target.focus();
  }
};
for (const b of el("clips").children) b.onclick = () => { clip = b.dataset.clip; renderFrame(); };
for (const b of el("lines").children) b.onclick = () => { line = b.dataset.line; renderDex(); };
el("language").onclick = () => { english = !english; renderLanguage(); };
el("object").onchange = () => { page = 0; renderChart(); renderTable(); };
el("search").oninput = el("status").onchange = () => { page = 0; renderTable(); };
function turnPage(step) {
  page += step;
  renderTable();
  if (el("records").getBoundingClientRect().top < 0) el("lookup").scrollIntoView();
}
el("back").onclick = () => turnPage(-1);
el("forward").onclick = () => turnPage(1);
function reset(search) {
  el("object").value = "";
  el("search").value = search;
  el("status").value = "all";
  page = 0;
  renderChart();
  renderTable();
}
el("reset").onclick = () => reset("");
el("jump").onclick = () => reset(cases[clip].id);
new ResizeObserver(renderChart).observe(el("chart"));
renderLanguage();
