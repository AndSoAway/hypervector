/*
 * Copyright (c) 2024 HyperVec Authors. All rights reserved.
 *
 * This source code is licensed under the Mulan Permissive Software License v2
 * (the "License") found in the LICENSE file in the root directory of this
 * source tree.
 */

#include "eval/compare_html.h"

#include <fstream>
#include <stdexcept>
#include <string>

namespace hypervec::eval_cli {
namespace {

std::string EscapeEmbeddedJson(std::string_view json) {
  std::string escaped;
  escaped.reserve(json.size());
  for (size_t offset = 0; offset < json.size(); ++offset) {
    const unsigned char character = static_cast<unsigned char>(json[offset]);
    switch (character) {
      case '<':
        escaped += "\\u003c";
        break;
      case '>':
        escaped += "\\u003e";
        break;
      case '&':
        escaped += "\\u0026";
        break;
      case 0xe2:
        if (offset + 2 < json.size() &&
            static_cast<unsigned char>(json[offset + 1]) == 0x80 &&
            (static_cast<unsigned char>(json[offset + 2]) == 0xa8 ||
             static_cast<unsigned char>(json[offset + 2]) == 0xa9)) {
          escaped += static_cast<unsigned char>(json[offset + 2]) == 0xa8
                         ? "\\u2028"
                         : "\\u2029";
          offset += 2;
        } else {
          escaped.push_back(static_cast<char>(character));
        }
        break;
      default:
        escaped.push_back(static_cast<char>(character));
        break;
    }
  }
  return escaped;
}

constexpr std::string_view kJsonPlaceholder = "__HYPERVEC_REPORT_JSON__";

constexpr std::string_view kTemplate = R"HYPERVEC_HTML(<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HyperVec 性能对比与场景适用性评估</title>
<style>
:root {
  --ink: #202020;
  --muted: #626262;
  --faint: #888888;
  --rule: #c5c5c5;
  --soft-rule: #dedede;
  --serif: "Times New Roman", "Noto Serif CJK SC", "Songti SC", "SimSun", serif;
  --sans: "Times New Roman", "Noto Serif CJK SC", "Songti SC", "SimSun", serif;
}
* { box-sizing: border-box; }
html { max-width: 100%; overflow-x: hidden; }
body {
  margin: 0;
  background: #ffffff;
  color: var(--ink);
  font: 13px/1.65 var(--sans);
}
.paper { width: 100%; max-width: 1280px; margin: 0 auto; padding: 40px 40px 54px; }
header { display: flex; justify-content: space-between; align-items: flex-end; gap: 24px; }
h1 { margin: 0 0 9px; font: 500 29px/1.3 var(--serif); letter-spacing: .01em; }
.meta { margin: 0; color: var(--muted); font: italic 13px/1.6 var(--serif); }
button, select { border: 1px solid #b9b9b9; border-radius: 2px; background: #fff; color: var(--ink); padding: 6px 11px; font: 12px var(--sans); }
button { cursor: pointer; }
button:hover { border-color: var(--ink); }
button:focus-visible, select:focus-visible { outline: 2px solid #657b8c; outline-offset: 2px; }
.report-meta { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); margin: 22px 0 0; padding: 12px 0 13px; border-top: 1px solid var(--ink); border-bottom: 1px solid var(--rule); }
.meta-item { min-width: 0; padding: 0 16px; border-left: 1px solid var(--soft-rule); }
.meta-item:first-child { padding-left: 0; border-left: 0; }
.meta-item dt { color: var(--muted); font-size: 10px; letter-spacing: .04em; }
.meta-item dd { margin: 3px 0 0; font: 14px/1.4 var(--serif); overflow-wrap: anywhere; }
.status { margin: 13px 0 0; font-size: 12px; color: #3f6345; }
.notice { margin: 16px 0 0; padding: 10px 14px; border: 1px solid var(--rule); font-size: 12px; color: #555; }
.notice strong { display: block; margin-bottom: 5px; color: var(--ink); font-weight: 600; }
.notice ul { margin: 5px 0 0; padding-left: 18px; }
.notice li { margin: 3px 0; }
.notice.error { border-color: #b58c84; color: #793e35; }
section { margin-top: 36px; }
h2 { display: flex; align-items: baseline; gap: 12px; margin: 0 0 15px; padding-bottom: 9px; border-bottom: 1px solid var(--rule); font: 600 18px/1.4 var(--serif); }
h2 .number { color: var(--muted); font: italic 12px var(--serif); }
h3 { font-family: var(--serif); }
.section-intro { margin: -3px 0 14px; color: var(--muted); font-size: 11px; }
.findings { border-top: 1px solid var(--soft-rule); }
.finding { display: grid; grid-template-columns: 112px minmax(0, 1fr); gap: 18px; padding: 10px 0; border-bottom: 1px solid var(--soft-rule); }
.finding-type { color: var(--muted); font: italic 11px var(--serif); }
.finding-text { margin: 0; overflow-wrap: anywhere; }
.scenarios { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); column-gap: 30px; }
.scenario { min-width: 0; padding: 12px 0 13px; border-bottom: 1px solid var(--soft-rule); }
.scenario:nth-child(-n+3) { border-top: 1px solid var(--soft-rule); }
.scenario-label { color: var(--muted); font-size: 11px; }
.scenario-winner { margin-top: 4px; font: 600 15px/1.4 var(--serif); overflow-wrap: anywhere; }
.scenario-value { margin-top: 3px; font: 13px var(--serif); font-variant-numeric: tabular-nums; }
.scenario-note { margin-top: 6px; color: var(--muted); font-size: 10px; line-height: 1.55; }
.scenario-note ul { margin: 0; padding: 0; list-style: none; }
.scenario-note li { margin-top: 2px; }
.curve-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px; margin: 0 0 13px; }
.control-label { color: var(--muted); font-size: 11px; }
.filter-group { display: flex; flex-wrap: wrap; gap: 5px; }
.filter-button { padding: 4px 9px; font-size: 11px; }
.filter-button[aria-pressed="true"] { border-color: var(--ink); background: #eeeeee; font-weight: 600; }
.chart-legend { display: flex; flex-wrap: wrap; gap: 5px 15px; margin: 0 0 16px; padding: 9px 0; border-top: 1px solid var(--soft-rule); border-bottom: 1px solid var(--soft-rule); }
.legend-item { display: inline-flex; align-items: center; gap: 5px; min-width: 0; padding: 2px 0; border: 0; background: transparent; font: 11px var(--serif); text-align: left; }
.legend-item:hover { border: 0; text-decoration: underline; text-underline-offset: 3px; }
.legend-item[aria-pressed="false"] { opacity: .38; text-decoration: line-through; }
.legend-item svg { flex: 0 0 auto; }
.legend-label { max-width: 230px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.charts { display: grid; grid-template-columns: minmax(0, 1fr); gap: 34px; }
figure { margin: 0; min-width: 0; }
.plot { display: block; width: 100%; height: auto; }
figcaption { max-width: 1050px; margin: 9px auto 0; text-align: center; font: 12px/1.55 var(--serif); }
.empty { padding: 22px 8px; border-top: 1px solid var(--soft-rule); border-bottom: 1px solid var(--soft-rule); color: var(--muted); text-align: center; font-size: 12px; }
.subsection-title { margin: 25px 0 8px; font: 500 14px var(--serif); }
.metric-head { display: flex; justify-content: space-between; align-items: baseline; gap: 16px; margin: 20px 0 9px; }
.metric-head label { color: var(--muted); font-size: 12px; }
select { margin-left: 7px; padding: 5px 9px; }
.table-scroll { width: 100%; max-width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; }
table { width: 100%; min-width: 860px; border-collapse: collapse; font: 12px var(--sans); font-variant-numeric: tabular-nums; }
table.metrics-table { min-width: 1260px; }
table.deployment-table { min-width: 1390px; }
table.compact-table { min-width: 720px; }
caption { padding: 7px 0; color: var(--muted); text-align: left; font-size: 11px; }
th, td { padding: 8px 8px; text-align: right; white-space: nowrap; border-bottom: 1px solid #e7e7e7; }
thead { border-top: 1.4px solid var(--ink); border-bottom: .8px solid var(--ink); }
tbody tr:last-child { border-bottom: 1.4px solid var(--ink); }
tbody tr:last-child td { border-bottom: 0; }
th { color: #454545; font-size: 11px; font-weight: 500; }
th:first-child, td:first-child { padding-left: 0; text-align: left; }
td:last-child, th:last-child { padding-right: 0; }
.leader { font-weight: 650; }
.config-name { font-weight: 500; overflow-wrap: anywhere; white-space: normal; }
.config-detail { margin-top: 2px; color: var(--muted); font-size: 10px; font-weight: 400; }
.hint { margin: 9px 0 0; color: var(--muted); font-size: 11px; }
.bars { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 28px 36px; }
.bar-group { min-width: 0; }
.bar-group h3 { margin: 0 0 9px; font: 500 14px var(--serif); }
.bar-row { display: grid; grid-template-columns: minmax(105px, 170px) minmax(40px, 1fr) 82px; align-items: center; gap: 11px; margin: 7px 0; }
.bar-label { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 11px; }
.bar-track { height: 6px; background: #ededed; }
.bar-fill { height: 100%; }
.bar-value { text-align: right; font: 12px var(--serif); font-variant-numeric: tabular-nums; }
.summary { border-top: 1px solid var(--soft-rule); }
.summary-item { padding: 11px 0; border-bottom: 1px solid var(--soft-rule); }
.summary-item strong { display: block; margin-bottom: 3px; font: 600 13px var(--serif); }
.summary-item p { margin: 0; color: #505050; font-size: 12px; }
.process-block { margin-top: 18px; }
.process-block h3 { margin: 0 0 7px; font: 500 13px var(--serif); }
footer { margin-top: 34px; padding-top: 12px; border-top: 1px solid var(--rule); color: var(--muted); font-size: 11px; }
@media (max-width: 900px) {
  .paper { padding-right: 26px; padding-left: 26px; }
  .report-meta { grid-template-columns: repeat(3, minmax(0, 1fr)); row-gap: 14px; }
  .meta-item:nth-child(4) { padding-left: 0; border-left: 0; }
  .bars { grid-template-columns: 1fr; gap: 24px; }
  .scenarios { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .scenario:nth-child(-n+3) { border-top: 0; }
  .scenario:nth-child(-n+2) { border-top: 1px solid var(--soft-rule); }
  .legend-label { max-width: 180px; }
}
@media (max-width: 560px) {
  .paper { padding: 25px 16px 38px; }
  header { align-items: flex-start; gap: 12px; }
  h1 { font-size: 21px; }
  header button { flex: 0 0 auto; padding: 5px 8px; font-size: 11px; }
  .report-meta { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .meta-item:nth-child(3), .meta-item:nth-child(5) { padding-left: 0; border-left: 0; }
  .meta-item:nth-child(4) { padding-left: 16px; border-left: 1px solid var(--soft-rule); }
  .scenarios { grid-template-columns: 1fr; }
  .scenario:nth-child(-n+2) { border-top: 0; }
  .scenario:first-child { border-top: 1px solid var(--soft-rule); }
  .finding { grid-template-columns: 1fr; gap: 2px; }
  .metric-head { align-items: flex-start; flex-direction: column; gap: 8px; }
  .bar-row { grid-template-columns: 96px minmax(30px, 1fr) 72px; gap: 8px; }
  .legend-label { max-width: 145px; }
}
@media print {
  body { font-size: 10px; }
  html { overflow-x: visible; }
  .paper { max-width: none; padding: 0; }
  header { padding-bottom: 0; }
  .no-print, header button, select, .curve-controls { display: none !important; }
  section { margin-top: 22px; }
  figure, .finding, .scenario, tr { break-inside: avoid; }
  .charts { gap: 20px; }
  .chart-legend { margin-bottom: 10px; }
  .legend-item { opacity: 1 !important; text-decoration: none !important; }
  .table-scroll { overflow: visible; }
  table, table.metrics-table, table.deployment-table, table.compact-table { min-width: 0; font-size: 8px; }
  th, td { padding: 4px 3px; }
  .report-meta { margin-top: 14px; }
}
</style>
</head>
<body>
<div class="paper">
<header>
  <div>
    <h1>HyperVec 性能对比与场景适用性评估</h1>
    <p class="meta" id="subtitle"></p>
  </div>
  <button id="print" type="button" class="no-print">打印报告</button>
</header>
<dl class="report-meta">
  <div class="meta-item"><dt>数据集</dt><dd id="meta-dataset">未标注</dd></div>
  <div class="meta-item"><dt>查询</dt><dd id="meta-queries">未标注</dd></div>
  <div class="meta-item"><dt>近邻数 k</dt><dd id="meta-k">未标注</dd></div>
  <div class="meta-item"><dt>进程 × 查询线程</dt><dd id="meta-concurrency">未标注</dd></div>
  <div class="meta-item"><dt>实测轮次</dt><dd id="meta-rounds">未标注</dd></div>
</dl>
<div id="status"></div>
<section>
  <h2><span class="number">01</span>关键发现</h2>
  <div id="findings" class="findings"></div>
</section>
<section>
  <h2><span class="number">02</span>场景适配结论</h2>
  <div id="scenarios" class="scenarios"></div>
</section>
<section>
  <h2><span class="number">03</span>实测性能曲线</h2>
  <p class="section-intro">所有点均来自 configurations[].curve；插值结果仅在下方目标表使用。点击图例可隐藏或恢复对应系列。</p>
  <div class="curve-controls no-print">
    <span class="control-label">系列筛选</span>
    <div class="filter-group" role="group" aria-label="曲线系列筛选">
      <button type="button" class="filter-button" data-filter="all" aria-pressed="true">全部</button>
      <button type="button" class="filter-button" data-filter="graph" aria-pressed="false">图索引</button>
      <button type="button" class="filter-button" data-filter="ivf" aria-pressed="false">IVF</button>
      <button type="button" class="filter-button" data-filter="rerank" aria-pressed="false">精排</button>
      <button type="button" class="filter-button" data-filter="pareto" aria-pressed="false">Pareto</button>
    </div>
  </div>
  <div id="series-legend" class="chart-legend" aria-label="可点击曲线图例"></div>
  <p id="curve-limit" class="hint"></p>
  <div id="charts" class="charts"></div>
  <h3 class="subsection-title">Pareto 前沿记录</h3>
  <div id="pareto"></div>
</section>
<section>
  <h2><span class="number">04</span>多召回目标分析</h2>
  <p class="section-intro">前两名与差距直接采用 target_summary；逐配置指标采用 grid 插值，不外推。</p>
  <div id="target-summary"></div>
  <div class="metric-head"><span class="meta">同一召回水平下的指标插值</span><label class="no-print">召回目标 <select id="recall-select"></select></label></div>
  <div class="table-scroll"><table id="metrics" class="metrics-table"></table></div>
  <p class="hint">n/a = 超出实测范围或未采集该指标；延迟单位为 µs 或 ms，吞吐单位为 queries/s。</p>
</section>
<section id="st-section">
  <h2><span class="number">05</span>单线程逐查询时延</h2>
  <p class="section-intro">OMP=1，10,000 条查询串行逐条执行；每套配置选取最接近 Recall 0.90 的实测点，列出均值与分位数。</p>
  <div id="single-thread-latency"></div>
</section>
<section>
  <h2><span class="number">06</span>精排收益</h2>
  <p class="section-intro">同一索引与参数点的原始量化和原向量精排对照；Recall 增益以百分点（pp）表示。</p>
  <div id="rerank-analysis"></div>
</section>
<section>
  <h2><span class="number">07</span>资源开销</h2>
  <div id="bars" class="bars"></div>
</section>
<section>
  <h2><span class="number">08</span>逐配置适用性摘要</h2>
  <div id="qualitative" class="summary"></div>
</section>
</div>
<footer class="paper">hypervec_compare · 离线自包含报告 · 图表数据与嵌入 JSON 一致 <span id="generated"></span></footer>
<script type="application/json" id="report-data">__HYPERVEC_REPORT_JSON__</script>
<script>
"use strict";
const report = JSON.parse(document.getElementById("report-data").textContent);
const allConfigurations = Array.isArray(report.configurations) ? report.configurations : [];
const inlineDeploymentConfigs = allConfigurations.filter(config => finite(config.processes) && config.processes > 1);
const configs = allConfigurations.filter(config => !(finite(config.processes) && config.processes > 1));
const deploymentConfigs = [...new Map([...array(report.deployment_configurations), ...inlineDeploymentConfigs].map(config => [`${config.label || ""}|${config.source_file || ""}|${config.processes || 1}|${config.concurrency || 0}`, config])).values()];
const deploymentLabels = new Set(deploymentConfigs.map(config => config.label));
const configByLabel = new Map([...configs, ...deploymentConfigs].map(config => [config.label, config]));
function isDeploymentLabel(label) { return deploymentLabels.has(label); }
const comparability = report.comparability || {status: "incompatible", issues: ["报告缺少可比性元数据"], warnings: []};
const comparable = comparability.status === "comparable";
const grids = Array.isArray(report.grid) ? report.grid : [];
const palette = ["#C05A4E", "#5E8B8B", "#8A9A5B", "#4A6E8C", "#B08A3E", "#8B7A9E", "#6F7F73", "#A87C68", "#6C7290", "#9A6F7D", "#6E6E68"];
const markers = ["circle", "square", "triangle", "diamond", "plus", "cross", "pentagon", "hexagon", "star", "triangle-down", "hourglass"];
const scenarioNames = {batch_throughput: "批量吞吐", memory_footprint: "内存受限", build_cost: "频繁构建", accuracy_ceiling: "高召回检索"};
const scenarioOrder = ["batch_throughput", "memory_footprint", "build_cost", "accuracy_ceiling"];
const findingTypeNames = {throughput: "吞吐", latency: "延迟", memory: "内存", rerank: "精排", deployment: "部署", pareto: "Pareto", recall: "召回", build: "构建", general: "发现"};
const graphFormats = ["hnsw", "nsg", "nsw", "vamana", "nndescent", "diskann"];
const svgNS = "http://www.w3.org/2000/svg";
function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined && text !== null) element.textContent = String(text);
  if (className) element.className = className;
  return element;
}
function svg(tag, attributes, text) {
  const element = document.createElementNS(svgNS, tag);
  Object.entries(attributes || {}).forEach(([key, value]) => element.setAttribute(key, String(value)));
  if (text !== undefined) element.textContent = String(text);
  return element;
}
function array(value) { return Array.isArray(value) ? value : []; }
function finite(value) { return typeof value === "number" && Number.isFinite(value); }
function field(object, names) {
  if (!object || typeof object !== "object") return undefined;
  for (const name of names) {
    if (object[name] !== undefined && object[name] !== null && object[name] !== "") return object[name];
  }
  return undefined;
}
function coalesce(...values) {
  for (const value of values) if (value !== undefined && value !== null) return value;
  return undefined;
}
function number(value, digits = 1) { return finite(value) ? value.toLocaleString("zh-CN", {maximumFractionDigits: digits}) : "n/a"; }
function bytes(value) {
  if (!finite(value)) return "n/a";
  if (value >= 1073741824) return (value / 1073741824).toFixed(2) + " GiB";
  if (value >= 1048576) return (value / 1048576).toFixed(1) + " MiB";
  if (value >= 1024) return (value / 1024).toFixed(1) + " KiB";
  return value.toFixed(0) + " B";
}
function latency(value) { return !finite(value) ? "n/a" : value >= 1000 ? (value / 1000).toFixed(2) + " ms" : number(value, 1) + " µs"; }
function recall(value) { return finite(value) ? (value * 100).toFixed(2) + "%" : "n/a"; }
function recallDelta(value) { return finite(value) ? (value > 0 ? "+" : "") + (value * 100).toFixed(2) + " pp" : "n/a"; }
function ratio(value) { return finite(value) ? number(value, 3) + "×" : "n/a"; }
function retainedRatio(value) { return finite(value) ? (value * 100).toFixed(1) + "%" : "n/a"; }
function metricValue(value, unit) {
  if (!finite(value)) return "n/a";
  if (unit === "qps") return number(value, 1) + " QPS";
  if (unit === "us") return latency(value);
  if (unit === "bytes") return bytes(value);
  if (unit === "s") return number(value, 2) + " s";
  if (unit === "recall") return recall(value);
  return number(value);
}
function configColor(index) { return palette[index % palette.length]; }
function commonConfigField(names) {
  if (!configs.length) return undefined;
  const values = configs.map(config => field(config, names));
  if (values.some(value => value === undefined)) return undefined;
  const serialized = values.map(value => JSON.stringify(value));
  return serialized.every(value => value === serialized[0]) ? values[0] : undefined;
}
function datasetName(value) {
  if (value && typeof value === "object") return field(value, ["name", "dataset_name", "base_name", "base_file", "path"]);
  return value;
}
function processCount(config) { return finite(config.processes) && config.processes > 0 ? config.processes : 1; }
function processThreads(config) {
  const processes = processCount(config);
  if (processes > 1 && finite(config.process_threads) && config.process_threads > 0) return config.process_threads;
  if (config.query_batch_size > 1 && finite(config.omp_max_threads) && config.omp_max_threads > 0) return config.omp_max_threads;
  if (finite(config.concurrency) && config.concurrency > 0) return config.concurrency;
  if (finite(config.process_threads) && config.process_threads > 0) return config.process_threads;
  return undefined;
}
function topology(config) {
  if (!config) return "未标注";
  const threads = processThreads(config);
  if (finite(threads)) return `${processCount(config)}×${number(threads, 1)}`;
  if (finite(config.concurrency)) return `${processCount(config)} 进程 / ${number(config.concurrency, 0)} 总线程`;
  return "未标注";
}
function parameterText(config, point) {
  const parameters = field(point, ["parameters", "parameter", "search_parameters"]);
  const value = field(point, ["value", "parameter_value"]);
  let text = "未标注";
  if (parameters && typeof parameters === "object") text = JSON.stringify(parameters);
  else if (parameters !== undefined) text = String(parameters);
  else if (config && config.parameter_family) text = config.parameter_family;
  if (value !== undefined) text += (parameters !== undefined ? "=" : " · value=") + (typeof value === "object" ? JSON.stringify(value) : String(value));
  return text;
}
const rerankLabels = new Set();
array(report.rerank_analysis).forEach(entry => {
  ["label", "rerank_label", "rerank_configuration"].forEach(key => {
    if (typeof entry[key] === "string") rerankLabels.add(entry[key]);
  });
});
function isRerank(config) {
  const label = String(config.label || "");
  return rerankLabels.has(label) || label.toUpperCase().includes("RR") || /re-?rank|精排/i.test(label) || Boolean(config.rerank && config.rerank.enabled);
}
function seriesFamily(config) {
  if (isRerank(config)) return "rerank";
  const format = String(config.format_name || "").toLowerCase().replace(/[^a-z0-9]/g, "");
  if (graphFormats.some(name => format.includes(name))) return "graph";
  if (format.includes("ivf")) return "ivf";
  return "other";
}
const paretoEntries = array(report.pareto_front);
function paretoEntryLabel(entry) {
  if (typeof entry === "string") return entry;
  return field(entry, ["label", "configuration", "config_label", "configuration_label"]);
}
const paretoLabels = new Set(paretoEntries.map(paretoEntryLabel).filter(label => typeof label === "string"));
function pointIsPareto(config, point) {
  if (point.pareto === true) return true;
  return paretoEntries.some(rawEntry => {
    if (!rawEntry || typeof rawEntry !== "object") return false;
    const nested = rawEntry.point && typeof rawEntry.point === "object" ? rawEntry.point : rawEntry;
    const label = paretoEntryLabel(rawEntry) || paretoEntryLabel(nested);
    if (label !== config.label) return false;
    if (finite(rawEntry.point_index) && configs.indexOf(config) >= 0) {
      const pointIndex = array(config.curve).indexOf(point);
      if (rawEntry.point_index === pointIndex) return true;
    }
    const targetRecall = field(nested, ["recall"]);
    return finite(targetRecall) && finite(point.recall) && Math.abs(targetRecall - point.recall) < 1e-9;
  });
}
function configHasPareto(config) {
  return paretoLabels.has(config.label) || array(config.curve).some(point => pointIsPareto(config, point));
}
const chartConfigs = configs.filter(config => array(config.curve).some(point => finite(point.recall))).slice(0, 11);
function canonicalSeriesLabel(config) {
  const label = String(config.label || "").toLowerCase().replace(/\s*\(\d+\)\s*$/, "");
  const base = label.replace(/(?:rerank|re-?rank|rr|精排).*$/i, "").replace(/[\s+_\-–—/]+$/, "");
  return base + "|" + String(config.format_name || "").toLowerCase();
}
const styleIndices = new Map();
const seriesStyles = new Map();
chartConfigs.forEach(config => {
  const base = canonicalSeriesLabel(config);
  if (!styleIndices.has(base)) styleIndices.set(base, styleIndices.size);
  const index = styleIndices.get(base);
  seriesStyles.set(config.label, {color: configColor(index), marker: markers[index % markers.length], dashed: isRerank(config), index});
});
function seriesStyle(config) { return seriesStyles.get(config.label) || {color: "#666666", marker: "circle", dashed: false, index: 0}; }
let activeFilter = "all";
const hiddenLabels = new Set();
let printRendering = false;
function renderHeader() {
  const scenarioText = finite(report.scenario_recall) ? ` · 场景召回 ${(report.scenario_recall * 100).toFixed(1)}%` : "";
  document.getElementById("subtitle").textContent = `${configs.length} 组主评测配置${scenarioText} · HyperVec evaluation report`;
  const dataset = datasetName(field(report, ["dataset_name", "dataset"]) || commonConfigField(["dataset_name", "dataset", "base_name"]));
  const queryCount = coalesce(commonConfigField(["query_count"]), field(report, ["query_count"]), field(report.workload, ["query_count"]));
  const k = coalesce(commonConfigField(["k"]), field(report, ["k"]), field(report.workload, ["k"]));
  const rounds = coalesce(commonConfigField(["measured_rounds", "measurement_rounds", "measured_repetitions", "measurement_repetitions", "repetitions", "rounds"]), field(report, ["measured_rounds", "measurement_rounds", "measured_repetitions", "measurement_repetitions", "repetitions"]), field(report.workload, ["measured_runs", "measured_rounds"]), field(report.measurement, ["rounds", "repetitions"]));
  const topologies = [...new Set(configs.map(topology))];
  document.getElementById("meta-dataset").textContent = dataset === undefined ? "未标注" : String(dataset);
  document.getElementById("meta-queries").textContent = finite(queryCount) ? number(queryCount, 0) + " 条" : "未标注";
  document.getElementById("meta-k").textContent = finite(k) ? number(k, 0) : "未标注";
  document.getElementById("meta-concurrency").textContent = topologies.length ? topologies.join("；") : "未标注";
  document.getElementById("meta-rounds").textContent = rounds === undefined ? "未标注" : (finite(rounds) ? number(rounds, 0) + " 次" : String(rounds));
  const generated = field(report, ["generated_at", "generation_time", "created_at"]);
  document.getElementById("generated").textContent = generated === undefined ? "" : `· ${generated}`;
}
renderHeader();
document.getElementById("print").addEventListener("click", () => window.print());
function renderStatus() {
  const container = document.getElementById("status");
  const issues = array(comparability.issues);
  const warnings = array(comparability.warnings);
  if (comparable && !warnings.length) {
    return;
  }
  const box = node("aside", undefined, "notice" + (comparable ? "" : " error"));
  box.appendChild(node("strong", comparable ? "执行环境差异" : "工作负载不可比 · 场景排名已禁用"));
  const messages = (comparable ? warnings : issues.concat(warnings)).slice();
  if (messages.length) {
    const list = node("ul");
    messages.forEach(message => list.appendChild(node("li", message)));
    box.appendChild(list);
  }
  container.appendChild(box);
}
function findingText(entry) {
  if (typeof entry === "string") return entry;
  return field(entry, ["text_zh", "text_cn", "text_zh_CN", "zh_text", "chinese_text", "text", "message", "description", "content", "summary", "文本", "内容", "结论", "说明"]);
}
function renderFindings() {
  const container = document.getElementById("findings");
  const findings = array(report.findings).filter(entry => {
    const kind = field(entry, ["kind", "type", "category"]);
    return kind !== "deployment_qps_scaling" && kind !== "deployment";
  });
  if (!findings.length) {
    container.appendChild(node("div", "未采集关键发现", "empty"));
    return;
  }
  findings.forEach(entry => {
    const type = typeof entry === "object" && entry ? field(entry, ["type", "category", "类型"]) : "general";
    const text = findingText(entry);
    const item = node("article", undefined, "finding");
    item.appendChild(node("div", findingTypeNames[type] || type || "发现", "finding-type"));
    item.appendChild(node("p", text === undefined ? "未采集结论文本" : text, "finding-text"));
    container.appendChild(item);
  });
}
function renderScenarios() {
  const container = document.getElementById("scenarios");
  const scenarios = report.scenarios || {};
  const keys = scenarioOrder.filter(key => scenarios[key]);
  if (!keys.length) {
    container.appendChild(node("div", "未采集场景适配结论", "empty"));
    return;
  }
  keys.forEach(key => {
    const scenario = scenarios[key];
    const reportedWinner = comparable ? scenario.winner : null;
    const deploymentWinner = Boolean(reportedWinner && isDeploymentLabel(reportedWinner));
    const winner = deploymentWinner ? null : reportedWinner;
    const item = node("article", undefined, "scenario");
    item.appendChild(node("div", scenarioNames[key] || scenario.display || key, "scenario-label"));
    item.appendChild(node("div", winner || "无推荐配置", "scenario-winner"));
    item.appendChild(node("div", winner ? metricValue(scenario.winner_value, scenario.unit) : "—", "scenario-value"));
    container.appendChild(item);
  });
}
function polygonMarker(kind, cx, cy, color, size) {
  const sides = kind === "pentagon" ? 5 : kind === "hexagon" ? 6 : kind === "star" ? 10 : 0;
  const points = [];
  if (sides) {
    for (let index = 0; index < sides; ++index) {
      const angle = -Math.PI / 2 + index * Math.PI * 2 / sides;
      const radius = kind === "star" && index % 2 ? size * .48 : size + 1;
      points.push(`${cx + Math.cos(angle) * radius},${cy + Math.sin(angle) * radius}`);
    }
  } else if (kind === "triangle-down") {
    points.push(`${cx - size - 1},${cy - size}`, `${cx + size + 1},${cy - size}`, `${cx},${cy + size + 1}`);
  } else if (kind === "hourglass") {
    points.push(`${cx - size},${cy - size}`, `${cx + size},${cy - size}`, `${cx - size},${cy + size}`, `${cx + size},${cy + size}`);
  }
  return svg("polygon", {points: points.join(" "), fill: color, stroke: "#333", "stroke-width": .5});
}
function marker(kind, cx, cy, color, size = 4) {
  if (kind === "circle") return svg("circle", {cx, cy, r: size, fill: color, stroke: "#333", "stroke-width": .5});
  if (kind === "square") return svg("rect", {x: cx - size, y: cy - size, width: size * 2, height: size * 2, fill: color, stroke: "#333", "stroke-width": .5});
  if (kind === "triangle") return svg("polygon", {points: `${cx},${cy - size - 1} ${cx - size - 1},${cy + size} ${cx + size + 1},${cy + size}`, fill: color, stroke: "#333", "stroke-width": .5});
  if (kind === "diamond") return svg("polygon", {points: `${cx},${cy - size - 1} ${cx - size - 1},${cy} ${cx},${cy + size + 1} ${cx + size + 1},${cy}`, fill: color, stroke: "#333", "stroke-width": .5});
  if (["pentagon", "hexagon", "star", "triangle-down", "hourglass"].includes(kind)) return polygonMarker(kind, cx, cy, color, size);
  const path = kind === "plus" ? `M${cx - size},${cy}H${cx + size}M${cx},${cy - size}V${cy + size}` : `M${cx - size},${cy - size}L${cx + size},${cy + size}M${cx - size},${cy + size}L${cx + size},${cy - size}`;
  return svg("path", {d: path, fill: "none", stroke: color, "stroke-width": 1.5});
}
function configPassesFilter(config) {
  if (activeFilter === "all") return true;
  if (activeFilter === "pareto") return configHasPareto(config);
  return seriesFamily(config) === activeFilter;
}
function filteredConfigs(includeAll = false) {
  const candidates = includeAll ? chartConfigs : chartConfigs.filter(configPassesFilter);
  return includeAll ? candidates : candidates.filter(config => !hiddenLabels.has(config.label));
}
function renderSeriesLegend() {
  const legendBox = document.getElementById("series-legend");
  legendBox.replaceChildren();
  const items = printRendering ? chartConfigs : chartConfigs.filter(configPassesFilter);
  if (!items.length) {
    legendBox.appendChild(node("span", "当前筛选无可绘制系列", "config-detail"));
    return;
  }
  items.forEach(config => {
    const style = seriesStyle(config);
    const visible = printRendering || !hiddenLabels.has(config.label);
    const entry = node("button", undefined, "legend-item");
    entry.type = "button";
    entry.setAttribute("aria-pressed", String(visible));
    entry.setAttribute("data-series-index", String(chartConfigs.indexOf(config)));
    entry.title = `${config.label} · ${topology(config)} · 点击${visible ? "隐藏" : "恢复"}`;
    const icon = svg("svg", {width: 32, height: 14, viewBox: "0 0 32 14", "aria-hidden": "true"});
    const lineAttributes = {x1: 1, y1: 7, x2: 29, y2: 7, stroke: style.color, "stroke-width": 1.6};
    if (style.dashed) lineAttributes["stroke-dasharray"] = "5 3";
    icon.appendChild(svg("line", lineAttributes));
    icon.appendChild(marker(style.marker, 16, 7, style.color, 3.2));
    entry.appendChild(icon);
    entry.appendChild(node("span", config.label, "legend-label"));
    entry.addEventListener("click", () => {
      if (hiddenLabels.has(config.label)) hiddenLabels.delete(config.label);
      else hiddenLabels.add(config.label);
      renderChartArea();
      const replacement = legendBox.querySelector(`[data-series-index="${chartConfigs.indexOf(config)}"]`);
      if (replacement) replacement.focus();
    });
    legendBox.appendChild(entry);
  });
}
function pointTooltip(config, point) {
  const lines = [config.label, parameterText(config, point), `Recall ${recall(point.recall)}`, `QPS ${number(point.queries_per_second, 2)}`];
  if (pointIsPareto(config, point)) lines.push("Pareto 非支配点");
  if (point.dominated_by !== undefined && point.dominated_by !== null) lines.push("dominated_by: " + (Array.isArray(point.dominated_by) ? point.dominated_by.join(", ") : String(point.dominated_by)));
  return lines.join("\n");
}
function recallDomain(points) {
  const values = points.map(point => point.recall);
  let start = Math.max(0, Math.floor(Math.min(...values) * 20) / 20);
  let end = Math.min(1, Math.ceil(Math.max(...values) * 20) / 20);
  if (start === end) {
    start = Math.max(0, start - 0.05);
    end = Math.min(1, end + 0.05);
  }
  const ticks = [];
  for (let value = Math.round(start * 20); value <= Math.round(end * 20); ++value) ticks.push(value / 20);
  return {start, end, ticks};
}
function mantissa(value) {
  const exponent = Math.floor(Math.log10(value) + 1e-9);
  return Math.round((value / Math.pow(10, exponent)) * 100) / 100;
}
function logScale(values) {
  const low = Math.min(...values), high = Math.max(...values);
  const candidates = [];
  for (let exponent = Math.floor(Math.log10(low)) - 1; exponent <= Math.ceil(Math.log10(high)) + 1; ++exponent) {
    [1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9].forEach(multiplier => candidates.push(multiplier * Math.pow(10, exponent)));
  }
  candidates.sort((left, right) => left - right);
  let lower = candidates.filter(value => value <= low / 1.05).pop();
  let upper = candidates.find(value => value >= high * 1.05);
  if (lower === undefined) lower = candidates[0];
  if (upper === undefined) upper = candidates[candidates.length - 1];
  if (lower === upper) {
    const index = candidates.indexOf(lower);
    lower = candidates[Math.max(0, index - 1)];
    upper = candidates[Math.min(candidates.length - 1, index + 1)];
  }
  const epsilon = 1e-9;
  const inside = candidates.filter(value => value >= lower - epsilon && value <= upper + epsilon);
  let major = inside.filter(value => [1, 2, 5].includes(mantissa(value)));
  if (major.length < 2) major = inside;
  return {lower, upper, ticks: inside.map(value => ({value, major: major.includes(value), label: logLabel(value)}))};
}
function logLabel(value) {
  const exponent = Math.floor(Math.log10(value) + 1e-9);
  if (exponent <= 1) return String(Math.round(value * 100) / 100);
  const base = powerLabel(exponent);
  const multiplier = mantissa(value);
  return multiplier === 1 ? base : `${multiplier}×${base}`;
}
function powerLabel(exponent) {
  if (exponent === 0) return "1";
  if (exponent === 1) return "10";
  const superscript = {"0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹", "-": "⁻"};
  return "10" + String(exponent).split("").map(character => superscript[character]).join("");
}
function drawChart(container, valueKey, options) {
  const figure = node("figure");
  const series = filteredConfigs(printRendering).filter(config => valueKey !== "p99_latency_us" || !(config.query_batch_size > 1)).map(config => {
    const style = seriesStyle(config);
    return {
      config,
      color: style.color,
      marker: style.marker,
      dashed: style.dashed,
      points: array(config.curve).map(point => ({recall: point.recall, raw: point[valueKey], source: point}))
        .filter(point => finite(point.recall) && finite(point.raw) && point.raw > 0)
        .map(point => ({recall: point.recall, value: point.raw * (options.scale || 1), raw: point.raw, source: point.source}))
        .sort((left, right) => left.recall - right.recall)
    };
  }).filter(item => item.points.length);
  if (!series.length) {
    figure.appendChild(node("div", options.emptyText || "当前筛选未采集可绘制的实测数据", "empty"));
    figure.appendChild(node("figcaption", options.caption));
    container.appendChild(figure);
    return;
  }
  const allPoints = series.flatMap(item => item.points);
  const xDomain = recallDomain(allPoints);
  const width = 1160, height = options.primary ? 450 : 380;
  const margin = {left: 78, right: 24, top: 22, bottom: 58};
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const x = value => margin.left + (value - xDomain.start) / (xDomain.end - xDomain.start) * plotWidth;
  const drawing = svg("svg", {viewBox: `0 0 ${width} ${height}`, class: "plot", role: "img", "aria-label": options.label});
  drawing.appendChild(svg("rect", {x: margin.left, y: margin.top, width: plotWidth, height: plotHeight, fill: "#fff", stroke: "#333", "stroke-width": .9}));
  xDomain.ticks.forEach(value => {
    const xx = x(value);
    drawing.appendChild(svg("line", {x1: xx, y1: margin.top, x2: xx, y2: margin.top + plotHeight, stroke: "#d8d8d8", "stroke-width": .65, "stroke-dasharray": "2 3"}));
    drawing.appendChild(svg("line", {x1: xx, y1: margin.top + plotHeight, x2: xx, y2: margin.top + plotHeight - 5, stroke: "#333", "stroke-width": .8}));
    drawing.appendChild(svg("line", {x1: xx, y1: margin.top, x2: xx, y2: margin.top + 5, stroke: "#333", "stroke-width": .8}));
    drawing.appendChild(svg("text", {x: xx, y: height - 34, "text-anchor": "middle", "font-family": "var(--serif)", "font-size": 11, fill: "#333"}, value.toFixed(2)));
  });
  drawing.appendChild(svg("text", {x: margin.left + plotWidth / 2, y: height - 8, "text-anchor": "middle", "font-family": "var(--serif)", "font-size": 13, fill: "#222"}, "Recall@k"));
  const domain = logScale(allPoints.map(point => point.value));
  const y = value => margin.top + plotHeight - (Math.log10(value) - Math.log10(domain.lower)) / (Math.log10(domain.upper) - Math.log10(domain.lower)) * plotHeight;
  domain.ticks.forEach(tick => {
    const yy = y(tick.value);
    if (yy < margin.top - .5 || yy > margin.top + plotHeight + .5) return;
    drawing.appendChild(svg("line", {x1: margin.left, y1: yy, x2: margin.left + plotWidth, y2: yy, stroke: tick.major ? "#d8d8d8" : "#ececec", "stroke-width": .65, "stroke-dasharray": tick.major ? "2 3" : "1 4"}));
    if (!tick.major) return;
    drawing.appendChild(svg("line", {x1: margin.left, y1: yy, x2: margin.left + 5, y2: yy, stroke: "#333", "stroke-width": .8}));
    drawing.appendChild(svg("line", {x1: margin.left + plotWidth - 5, y1: yy, x2: margin.left + plotWidth, y2: yy, stroke: "#333", "stroke-width": .8}));
    drawing.appendChild(svg("text", {x: margin.left - 9, y: yy + 4, "text-anchor": "end", "font-family": "var(--serif)", "font-size": 11, fill: "#333"}, tick.label));
  });
  drawing.appendChild(svg("text", {x: 17, y: margin.top + plotHeight / 2, transform: `rotate(-90 17 ${margin.top + plotHeight / 2})`, "text-anchor": "middle", "font-family": "var(--serif)", "font-size": 13, fill: "#222"}, options.label));
  if (finite(report.scenario_recall) && report.scenario_recall >= xDomain.start && report.scenario_recall <= xDomain.end) {
    const xx = x(report.scenario_recall);
    const anchor = xx > margin.left + plotWidth - 105 ? "end" : "start";
    const labelX = anchor === "end" ? xx - 5 : xx + 5;
    drawing.appendChild(svg("line", {x1: xx, y1: margin.top, x2: xx, y2: margin.top + plotHeight, stroke: "#777", "stroke-width": .8, "stroke-dasharray": "5 3"}));
    drawing.appendChild(svg("text", {x: labelX, y: margin.top + 13, "text-anchor": anchor, "font-family": "var(--serif)", "font-size": 10, fill: "#666"}, `scenario ${report.scenario_recall.toFixed(2)}`));
  }
  series.forEach(item => {
    const coordinates = item.points.map(point => `${x(point.recall).toFixed(2)},${y(point.value).toFixed(2)}`).join(" ");
    if (item.points.length > 1) {
      const attributes = {points: coordinates, fill: "none", stroke: item.color, "stroke-width": 1.55, "stroke-linejoin": "round", "stroke-linecap": "round"};
      if (item.dashed) attributes["stroke-dasharray"] = "7 4";
      drawing.appendChild(svg("polyline", attributes));
    }
    const size = item.points.length > 14 ? 2.7 : 3.5;
    item.points.forEach(point => {
      const cx = x(point.recall), cy = y(point.value);
      const group = svg("g", {"class": "data-point"});
      group.appendChild(svg("title", {}, pointTooltip(item.config, point.source)));
      if (pointIsPareto(item.config, point.source)) group.appendChild(svg("circle", {cx, cy, r: size + 3.1, fill: "none", stroke: "#2f2f2f", "stroke-width": 1.05}));
      group.appendChild(marker(item.marker, cx, cy, item.color, size));
      group.appendChild(svg("circle", {cx, cy, r: 7, fill: "transparent", "pointer-events": "all"}));
      drawing.appendChild(group);
    });
  });
  figure.appendChild(drawing);
  figure.appendChild(node("figcaption", options.caption));
  container.appendChild(figure);
}
function renderChartArea() {
  renderSeriesLegend();
  const container = document.getElementById("charts");
  container.replaceChildren();
  drawChart(container, "queries_per_second", {primary: true, unit: "qps", label: "QPS (queries/s, log scale)", caption: "图 1　Recall–QPS（对数纵轴）。点为整批 OpenMP 64 线程实测值；Pareto 非支配点加外环，RR/精排系列使用同色虚线。悬停查看参数、Recall 与 QPS。", emptyText: "当前筛选未采集可绘制的 Recall–QPS 数据"});
  const curveConfigCount = configs.filter(config => array(config.curve).some(point => finite(point.recall))).length;
  const omitted = Math.max(0, curveConfigCount - chartConfigs.length);
  document.getElementById("curve-limit").textContent = omitted ? `为保持可读性仅绘制前 11 条曲线，另有 ${omitted} 条配置见指标表。` : "";
}
document.querySelectorAll(".filter-button").forEach(button => {
  button.addEventListener("click", () => {
    activeFilter = button.dataset.filter;
    document.querySelectorAll(".filter-button").forEach(item => item.setAttribute("aria-pressed", String(item === button)));
    renderChartArea();
  });
});
window.addEventListener("beforeprint", () => { printRendering = true; renderChartArea(); });
window.addEventListener("afterprint", () => { printRendering = false; renderChartArea(); });
function tableShell(headers, className = "") {
  const table = node("table", undefined, className);
  const head = node("thead"), row = node("tr");
  headers.forEach(label => row.appendChild(node("th", label)));
  head.appendChild(row);
  table.appendChild(head);
  const body = node("tbody");
  table.appendChild(body);
  return {table, body};
}
function scrollableTable(table, caption) {
  const scroll = node("div", undefined, "table-scroll");
  if (caption) table.insertBefore(node("caption", caption), table.firstChild);
  scroll.appendChild(table);
  return scroll;
}
function identityCell(label, detail) {
  const cell = node("td");
  cell.appendChild(node("div", label || "未标注", "config-name"));
  if (detail) cell.appendChild(node("div", detail, "config-detail"));
  return cell;
}
function renderPareto() {
  const container = document.getElementById("pareto");
  const records = [];
  if (paretoEntries.length) {
    paretoEntries.forEach(rawEntry => {
      const nested = rawEntry && typeof rawEntry === "object" && rawEntry.point && typeof rawEntry.point === "object" ? rawEntry.point : rawEntry;
      const label = paretoEntryLabel(rawEntry) || paretoEntryLabel(nested);
      if (isDeploymentLabel(label)) return;
      const config = configByLabel.get(label);
      const point = {
        parameters: coalesce(field(rawEntry, ["parameters", "parameter", "search_parameters"]), field(nested, ["parameters", "parameter", "search_parameters"])),
        value: coalesce(field(rawEntry, ["value", "parameter_value"]), field(nested, ["value", "parameter_value"]))
      };
      records.push({label: label || "未标注", config, point, recall: field(nested, ["recall"]), qps: field(nested, ["queries_per_second", "qps"]), p99: field(nested, ["p99_latency_us", "p99_us"])});
    });
  } else {
    configs.forEach(config => array(config.curve).forEach(point => {
      if (point.pareto === true) records.push({label: config.label, config, point, recall: point.recall, qps: point.queries_per_second, p99: point.p99_latency_us});
    }));
  }
  if (!records.length) {
    container.appendChild(node("div", "未采集 Pareto 前沿", "empty"));
    return;
  }
  const {table, body} = tableShell(["配置", "参数 / 值", "Recall", "QPS"], "compact-table");
  records.forEach(record => {
    const row = node("tr");
    row.appendChild(identityCell(record.label, record.config ? `${record.config.format_name} · ${topology(record.config)}` : ""));
    row.appendChild(node("td", parameterText(record.config, record.point)));
    row.appendChild(node("td", recall(record.recall)));
    row.appendChild(node("td", number(record.qps, 2)));
    body.appendChild(row);
  });
  container.appendChild(scrollableTable(table));
}
function summaryLeader(entry, rank) {
  const collections = ["leaders", "top", "top_two", "ranking", "entries"];
  let candidate;
  for (const key of collections) {
    if (Array.isArray(entry[key]) && entry[key][rank] !== undefined) { candidate = entry[key][rank]; break; }
  }
  const names = rank === 0 ? ["first", "best", "winner", "top1", "rank1"] : ["second", "runner_up", "runnerUp", "top2", "rank2"];
  if (candidate === undefined) candidate = field(entry, names);
  const labelKeys = rank === 0 ? ["first_label", "best_label", "winner_label", "top1_label", "rank1_label"] : ["second_label", "runner_up_label", "top2_label", "rank2_label"];
  const qpsKeys = rank === 0 ? ["first_qps", "best_qps", "winner_qps", "top1_qps", "rank1_qps"] : ["second_qps", "runner_up_qps", "top2_qps", "rank2_qps"];
  const label = typeof candidate === "string" ? candidate : coalesce(field(candidate, ["label", "configuration", "config_label"]), field(entry, labelKeys));
  const qps = finite(candidate) ? candidate : coalesce(field(candidate, ["qps", "queries_per_second", "throughput"]), field(entry, qpsKeys));
  return {label, qps};
}
function summaryGap(entry) {
  const gap = field(entry, ["gap", "difference"]);
  const absolute = coalesce(field(entry, ["qps_gap", "gap_qps", "throughput_gap", "qps_difference", "difference_qps"]), field(gap, ["qps", "absolute", "qps_absolute"]));
  const percent = coalesce(field(entry, ["qps_gap_percent", "gap_percent", "throughput_gap_percent"]), field(gap, ["percent"]));
  const fraction = coalesce(field(entry, ["qps_gap_fraction", "gap_fraction"]), field(gap, ["fraction"]));
  const gapRatio = coalesce(field(entry, ["qps_gap_ratio", "gap_ratio", "qps_ratio"]), field(gap, ["ratio"]));
  const parts = [];
  if (finite(absolute)) parts.push(number(absolute, 2) + " QPS");
  if (finite(percent)) parts.push(number(percent, 2) + "%");
  if (finite(fraction)) parts.push(number(fraction * 100, 2) + "%");
  if (finite(gapRatio)) parts.push(ratio(gapRatio));
  return parts.length ? parts.join(" / ") : "n/a";
}
function renderTargetSummary() {
  const container = document.getElementById("target-summary");
  const summaries = array(report.target_summary);
  if (!summaries.length) {
    container.appendChild(node("div", report.target_summary === undefined ? "未采集召回目标前两名摘要" : "无可配对的目标摘要数据", "empty"));
    return;
  }
  const {table, body} = tableShell(["召回目标", "第一名", "第一名 QPS", "第二名", "第二名 QPS", "差距"], "compact-table");
  let excluded = 0;
  summaries.forEach(entry => {
    const first = summaryLeader(entry, 0), second = summaryLeader(entry, 1);
    const target = field(entry, ["recall", "target_recall", "target"]);
    const row = node("tr");
    let rowExcluded = false;
    row.appendChild(node("td", recall(target)));
    [first, second].forEach(leader => {
      const deployment = isDeploymentLabel(leader.label);
      if (deployment) { ++excluded; rowExcluded = true; }
      const label = deployment ? "已排除部署对照" : leader.label || "n/a";
      const cell = node("td", label, !deployment && leader.label ? "leader" : "");
      cell.title = deployment ? "多进程聚合记录只用于部署对照，不递补或重算名次" : "";
      row.appendChild(cell);
      row.appendChild(node("td", deployment ? "n/a" : number(leader.qps, 2)));
    });
    row.appendChild(node("td", rowExcluded ? "n/a" : summaryGap(entry)));
    body.appendChild(row);
  });
  const caption = "前两名及差距直接来自 target_summary；页面不从 grid 重新排名。" + (excluded ? ` 已屏蔽 ${excluded} 个部署对照名次。` : "");
  container.appendChild(scrollableTable(table, caption));
}
function metricAt(grid, key, label) {
  const shortKey = key.endsWith("_latency_us") ? key.slice(0, -"_latency_us".length) : "";
  const mapping = grid[key] || (shortKey ? grid[shortKey] : null) || (key === "throughput" ? grid.qps : null);
  return mapping && typeof mapping === "object" ? mapping[label] : null;
}
function renderTable() {
  const table = document.getElementById("metrics");
  table.replaceChildren();
  if (!grids.length) {
    table.appendChild(node("caption", "未采集召回网格数据"));
    return;
  }
  const grid = grids[this.selectedIndex] || grids[0];
  table.appendChild(node("caption", `Recall 目标 ${recall(grid.recall)}`));
  const head = node("thead"), row = node("tr");
  ["配置 / 索引结构", "QPS", "RSS 增量", "峰值 RSS", "构建时间", "进程×线程", "采样批量", "实测点数", "召回上限"].forEach(label => row.appendChild(node("th", label)));
  head.appendChild(row);
  table.appendChild(head);
  const body = node("tbody");
  const columns = [["throughput", value => number(value, 1)]];
  configs.forEach(config => {
    const line = node("tr");
    line.appendChild(identityCell(config.label, `${config.format_name || "unknown"}${config.parameter_family ? " · " + config.parameter_family : ""}`));
    columns.forEach(([key, format]) => line.appendChild(node("td", format(metricAt(grid, key, config.label)))));
    line.appendChild(node("td", bytes(config.index_load_rss_delta_bytes)));
    line.appendChild(node("td", bytes(config.peak_rss_bytes)));
    line.appendChild(node("td", finite(config.build_seconds) ? number(config.build_seconds, 2) + " s" : "n/a"));
    line.appendChild(node("td", topology(config)));
    line.appendChild(node("td", config.query_batch_size > 0 ? config.query_batch_size : "n/a"));
    line.appendChild(node("td", finite(config.measured_points) ? config.measured_points : array(config.curve).length));
    line.appendChild(node("td", recall(config.max_recall)));
    body.appendChild(line);
  });
  table.appendChild(body);
}
function renderRecallSelector() {
  const select = document.getElementById("recall-select");
  if (!grids.length) {
    select.disabled = true;
    renderTable.call(select);
    return;
  }
  let selected = grids.findIndex(entry => entry.recall === report.scenario_recall);
  if (selected < 0) selected = 0;
  grids.forEach((entry, index) => {
    const option = node("option", recall(entry.recall));
    option.value = String(index);
    select.appendChild(option);
  });
  select.selectedIndex = selected;
  renderTable.call(select);
  select.addEventListener("change", renderTable);
}
function renderRerankAnalysis() {
  const container = document.getElementById("rerank-analysis");
  const entries = array(report.rerank_analysis).filter(entry => !isDeploymentLabel(entry.label));
  if (!entries.length) {
    container.appendChild(node("div", report.rerank_analysis === undefined ? "未采集精排分析" : "无可配对的精排数据", "empty"));
    return;
  }
  const {table, body} = tableShell(["精排配置", "参数 / 值", "候选数", "原始 Recall", "精排 Recall", "Recall 增益", "原始 QPS", "精排 QPS", "QPS 保留率"], "analysis-table");
  entries.forEach(entry => {
    const config = configByLabel.get(entry.label);
    const row = node("tr");
    row.appendChild(identityCell(entry.label, config ? `${config.format_name || "unknown"} · ${topology(config)}` : ""));
    row.appendChild(node("td", parameterText(config, entry)));
    row.appendChild(node("td", number(field(entry, ["candidates", "rerank_candidates"]), 0)));
    row.appendChild(node("td", recall(entry.baseline_recall)));
    row.appendChild(node("td", recall(entry.rerank_recall)));
    row.appendChild(node("td", recallDelta(entry.recall_gain)));
    row.appendChild(node("td", number(entry.baseline_qps, 2)));
    row.appendChild(node("td", number(entry.rerank_qps, 2)));
    row.appendChild(node("td", retainedRatio(entry.qps_ratio)));
    body.appendChild(row);
  });
  container.appendChild(scrollableTable(table, "配对、Recall 增益与 QPS 保留率均来自 rerank_analysis，不在页面端重新匹配或计算。"));
}
function deploymentIdentity(label) {
  const config = configByLabel.get(label);
  return identityCell(label, config ? topology(config) : "拓扑未标注");
}
function renderProcessMetrics(entries) {
  const container = document.getElementById("process-metrics");
  entries.filter(entry => array(entry.process_metrics).length).forEach(entry => {
    const block = node("div", undefined, "process-block");
    block.appendChild(node("h3", `${entry.label || entry.deployment_label || "部署记录"} · 每进程实测`));
    const {table, body} = tableShell(["进程", "QPS", "Recall", "RSS"], "compact-table");
    entry.process_metrics.forEach((metric, index) => {
      const row = node("tr");
      const label = coalesce(field(metric, ["label", "process", "process_id", "rank"]), index);
      row.appendChild(node("td", label));
      row.appendChild(node("td", number(field(metric, ["queries_per_second", "qps"]), 2)));
      row.appendChild(node("td", recall(metric.recall)));
      row.appendChild(node("td", bytes(field(metric, ["rss_bytes", "peak_rss_bytes"]))));
      body.appendChild(row);
    });
    block.appendChild(scrollableTable(table));
    container.appendChild(block);
  });
}
function renderDeploymentAnalysis() {
  const container = document.getElementById("deployment-analysis");
  document.getElementById("process-metrics").replaceChildren();
  const entries = array(report.deployment_analysis);
  if (!entries.length) {
    container.appendChild(node("div", report.deployment_analysis === undefined ? "未采集部署配对数据" : "无可配对的部署数据", "empty"));
    return;
  }
  const {table, body} = tableShell(["配置 / 参数", "基线部署", "扩展部署", "基线聚合 QPS", "扩展聚合 QPS", "QPS 比值", "基线总 RSS", "扩展总 RSS", "RSS 比值", "基线 Recall", "扩展 Recall", "Recall Δ"], "deployment-table");
  entries.forEach(entry => {
    const config = configByLabel.get(entry.label) || configByLabel.get(entry.deployment_label);
    const row = node("tr");
    row.appendChild(identityCell(entry.label, parameterText(config, entry)));
    row.appendChild(deploymentIdentity(entry.baseline_label));
    row.appendChild(deploymentIdentity(entry.deployment_label));
    row.appendChild(node("td", number(entry.baseline_qps, 2)));
    row.appendChild(node("td", number(entry.deployment_qps, 2)));
    row.appendChild(node("td", ratio(entry.qps_ratio)));
    row.appendChild(node("td", bytes(entry.baseline_rss_bytes)));
    row.appendChild(node("td", bytes(entry.deployment_rss_bytes)));
    row.appendChild(node("td", ratio(entry.rss_ratio)));
    row.appendChild(node("td", recall(entry.baseline_recall)));
    row.appendChild(node("td", recall(entry.deployment_recall)));
    row.appendChild(node("td", recallDelta(entry.recall_delta)));
    body.appendChild(row);
  });
  container.appendChild(scrollableTable(table));
  renderProcessMetrics(entries);
}
function renderBarGroup(parent, title, key, formatter, accessor) {
  const group = node("div", undefined, "bar-group");
  group.appendChild(node("h3", title));
  const read = accessor || (config => config[key]);
  const values = configs.map(read).filter(finite);
  if (!values.length) {
    group.appendChild(node("div", "未采集数据", "empty"));
    parent.appendChild(group);
    return;
  }
  const maximum = Math.max(...values, 1);
  configs.forEach((config, index) => {
    const value = read(config);
    const row = node("div", undefined, "bar-row");
    const label = node("div", config.label, "bar-label");
    label.title = config.label;
    row.appendChild(label);
    const track = node("div", undefined, "bar-track");
    const fill = node("div", undefined, "bar-fill");
    fill.style.width = finite(value) ? `${Math.max(value / maximum * 100, value > 0 ? 1 : 0)}%` : "0%";
    fill.style.backgroundColor = seriesStyles.has(config.label) ? seriesStyle(config).color : configColor(index);
    track.appendChild(fill);
    row.appendChild(track);
    row.appendChild(node("div", formatter(value), "bar-value"));
    group.appendChild(row);
  });
  parent.appendChild(group);
}
function renderBars() {
  const container = document.getElementById("bars");
  renderBarGroup(container, "加载索引 RSS 增量", "index_load_rss_delta_bytes", bytes);
  renderBarGroup(container, "峰值 RSS", "peak_rss_bytes", bytes);
  renderBarGroup(container, "索引构建时间", "build_seconds", value => finite(value) ? number(value, 2) + " s" : "n/a");
}
function renderQualitative() {
  const container = document.getElementById("qualitative");
  const entries = array(report.qualitative).filter(entry => !isDeploymentLabel(entry.label));
  if (!entries.length) {
    container.appendChild(node("div", "未采集逐配置适用性摘要", "empty"));
    return;
  }
  entries.forEach(entry => {
    const config = configByLabel.get(entry.label);
    const article = node("article", undefined, "summary-item");
    article.appendChild(node("strong", entry.label));
    if (config) {
      const points = finite(config.measured_points) ? config.measured_points : array(config.curve).length;
      article.appendChild(node("div", `${config.format_name || "unknown"} · ${topology(config)} · ${points} 个实测点 · 最高 Recall ${recall(config.max_recall)}`, "config-detail"));
    }
    const summary = (field(entry, ["summary_zh", "summary", "text", "内容", "说明"]) || "未采集摘要文本")
      .replaceAll("highest recall ceiling", "最高实测召回")
      .replaceAll("recall ceiling within 10% of the best", "实测召回与最佳配置相差不超过 10%");
    article.appendChild(node("p", summary));
    container.appendChild(article);
  });
}
function renderSingleThreadLatency() {
  const section = document.getElementById("st-section");
  const entries = array(report.single_thread_latency);
  if (!entries.length) {
    section.style.display = "none";
    return;
  }
  const container = document.getElementById("single-thread-latency");
  const {table, body} = tableShell(["配置", "参数", "Recall", "平均时延", "p50", "p95", "p99"], "compact-table");
  entries.forEach(entry => {
    const config = configByLabel.get(entry.label);
    const row = node("tr");
    row.appendChild(identityCell(entry.label, config ? config.format_name : entry.format_name));
    row.appendChild(node("td", parameterText(config, entry)));
    row.appendChild(node("td", recall(entry.recall)));
    row.appendChild(node("td", latency(entry.mean_latency_us)));
    row.appendChild(node("td", latency(entry.p50_latency_us)));
    row.appendChild(node("td", latency(entry.p95_latency_us)));
    row.appendChild(node("td", latency(entry.p99_latency_us)));
    body.appendChild(row);
  });
  container.appendChild(scrollableTable(table));
}
renderStatus();
renderFindings();
renderScenarios();
renderChartArea();
renderPareto();
renderTargetSummary();
renderSingleThreadLatency();
renderRecallSelector();
renderRerankAnalysis();
renderBars();
renderQualitative();
</script>
</body>
</html>
)HYPERVEC_HTML";

}  // namespace

void WriteComparisonHtmlFile(const std::filesystem::path& path,
                             std::string_view report_json) {
  const size_t placeholder = kTemplate.find(kJsonPlaceholder);
  if (placeholder == std::string_view::npos) {
    throw std::runtime_error(
        "comparison HTML template has no JSON placeholder");
  }
  std::ofstream out(path, std::ios::out | std::ios::trunc | std::ios::binary);
  if (!out.is_open()) {
    throw std::runtime_error("cannot open HTML output: " + path.string());
  }
  out.write(kTemplate.data(), static_cast<std::streamsize>(placeholder));
  const std::string escaped = EscapeEmbeddedJson(report_json);
  out.write(escaped.data(), static_cast<std::streamsize>(escaped.size()));
  const size_t suffix = placeholder + kJsonPlaceholder.size();
  out.write(kTemplate.data() + suffix,
            static_cast<std::streamsize>(kTemplate.size() - suffix));
  out.close();
  if (out.fail()) {
    throw std::runtime_error("cannot write HTML output: " + path.string());
  }
}

}  // namespace hypervec::eval_cli
