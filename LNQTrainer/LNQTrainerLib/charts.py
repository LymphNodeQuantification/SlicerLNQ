"""How the model is learning, one point per case she has completed.

Each point is the model's first look at a case, before she touched it, judged by what she then
certified: how many of her nodes it had found, how well its outlines overlapped hers, and how
many candidates it showed that she did not keep. No ground truth and no held-out cases are
involved, so this is the curve a real reader gets, and the place to see when more cases have
stopped making a difference.

Drawn with ECharts in a qSlicerWebWidget. ECharts is bundled (Resources/js): nothing is fetched
from the network, which matters at sites where the workstation has no outside access.
"""
from __future__ import annotations

import json
import os

import qt
import slicer

# Reference categorical slots 1-3, light and dark steps, used in fixed order.
_COLOURS = {
    "light": {"found": "#257de0", "overlap": "#f47230", "extra": "#00b894", "surface": "#ffffff",
              "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2"},
    "dark": {"found": "#338ced", "overlap": "#e76624", "extra": "#00a888", "surface": "#191919",
             "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "axis": "#474747"},
}

_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<style>html,body{margin:0;height:100%;background:@SURFACE@;overflow:hidden}
#c{width:100%;height:100%}</style>
<script src="echarts.min.js"></script></head><body><div id="c"></div><script>
var C = @COLOURS@;
var chart = echarts.init(document.getElementById('c'));
var text = {color: C.ink2, fontSize: 11};
function axisX(grid, labels) {
  return {type: 'category', gridIndex: grid, data: [], boundaryGap: true,
          axisLine: {lineStyle: {color: C.axis}}, axisTick: {show: false},
          axisLabel: labels ? text : {show: false}, name: labels ? 'Completed case' : '',
          nameLocation: 'middle', nameGap: 24, nameTextStyle: text};
}
function axisY(grid, max, unit) {
  return {type: 'value', gridIndex: grid, min: 0, max: max, minInterval: 1, splitNumber: 2,
          axisLabel: Object.assign({formatter: '{value}' + unit}, text),
          splitLine: {lineStyle: {color: C.grid}}};
}
function line(name, colour) {
  return {name: name, type: 'line', xAxisIndex: 0, yAxisIndex: 0, data: [], symbol: 'circle',
          symbolSize: 8, lineStyle: {width: 2, color: colour},
          itemStyle: {color: colour, borderColor: C.surface, borderWidth: 2}};
}
chart.setOption({
  animation: false, backgroundColor: C.surface, textStyle: {color: C.ink},
  title: [{text: 'Found on the model\\u2019s first look', left: 8, top: 4,
           textStyle: {color: C.ink, fontSize: 12, fontWeight: 'normal'}},
          {text: 'Candidates you did not keep', left: 8, top: '58%',
           textStyle: {color: C.ink, fontSize: 12, fontWeight: 'normal'}}],
  legend: {top: 24, left: 8, itemWidth: 14, itemHeight: 8, textStyle: text,
           data: ['Your nodes found', 'Outline overlap']},
  tooltip: {trigger: 'axis', axisPointer: {type: 'line', link: [{xAxisIndex: 'all'}]},
            backgroundColor: C.surface, borderColor: C.axis, textStyle: {color: C.ink, fontSize: 11},
            formatter: function (ps) {
              var r = rows[ps[0].dataIndex];
              return '<b>' + r['case'] + '</b> (case ' + r.order + ')<br>' +
                     r.tp + ' of ' + (r.tp + r.fn) + ' of your nodes found<br>' +
                     'outline overlap ' + Math.round(100 * r.dice) + '%<br>' +
                     r.fp + ' candidates you did not keep';
            }},
  axisPointer: {link: [{xAxisIndex: 'all'}]},
  grid: [{left: 44, right: 16, top: 50, height: '30%'},
         {left: 44, right: 16, top: '68%', bottom: 36}],
  xAxis: [axisX(0, false), axisX(1, true)],
  yAxis: [axisY(0, 100, '%'), axisY(1, null, '')],
  series: [line('Your nodes found', C.found), line('Outline overlap', C.overlap),
           {name: 'Candidates you did not keep', type: 'bar', xAxisIndex: 1, yAxisIndex: 1,
            data: [], barMaxWidth: 18, itemStyle: {color: C.extra, borderRadius: [4, 4, 0, 0]}}]
});
var rows = [];
function update(r) {
  rows = r;
  var x = r.map(function (d) { return String(d.order); });
  chart.setOption({
    xAxis: [{data: x}, {data: x}],
    series: [{data: r.map(function (d) { return d.tp + d.fn ? Math.round(100 * d.tp / (d.tp + d.fn)) : null; })},
             {data: r.map(function (d) { return Math.round(100 * d.dice); })},
             {data: r.map(function (d) { return d.fp; })}]
  });
}
window.addEventListener('resize', function () { chart.resize(); });
</script></body></html>"""


def summary(rows):
    """One sentence on the latest completed case, and one on the trend."""
    if not rows:
        return ("Nothing to show yet. Each case you complete adds a point: how much of it the "
                "model had already found before you started.")
    r = rows[-1]
    text = (f"Last completed case ({r['case']}): before you started, the model had found "
            f"{r['tp']} of your {r['tp'] + r['fn']} nodes and showed {r['fp']} "
            f"candidate{'' if r['fp'] == 1 else 's'} you did not keep.")
    if len(rows) >= 6:
        def found(part):
            hit = sum(x["tp"] for x in part)
            return 100.0 * hit / max(1, hit + sum(x["fn"] for x in part))
        now, before = found(rows[-3:]), found(rows[-6:-3])
        text += (f" Over the last three cases it found {now:.0f}% of your nodes; over the "
                 f"three before, {before:.0f}%.")
    return text


class LearningChart:
    def __init__(self):
        dark = slicer.app.palette().color(qt.QPalette.Window).lightness() < 128
        colours = _COLOURS["dark" if dark else "light"]
        self.widget = slicer.qSlicerWebWidget()
        self.widget.setMinimumHeight(260)
        self._ready = False
        self._rows = []
        self.widget.connect("loadFinished(bool)", self._loaded)
        folder = os.path.join(os.path.dirname(os.path.dirname(__file__)), "Resources", "js")
        page = _PAGE.replace("@SURFACE@", colours["surface"]).replace("@COLOURS@",
                                                                      json.dumps(colours))
        self.widget.setHtml(page, qt.QUrl.fromLocalFile(folder + os.sep))

    def _loaded(self, ok):
        self._ready = bool(ok)
        self._push()

    def update(self, rows):
        if rows != self._rows:
            self._rows = list(rows)
            self._push()

    def _push(self):
        if self._ready:
            self.widget.evalJS(f"update({json.dumps(self._rows)})")
