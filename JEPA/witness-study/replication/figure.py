"""Build the three-panel evidence figure from the frozen, aggregated results."""
import json
from pathlib import Path

from reportlab.graphics import renderPDF
from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.shapes import Drawing, String, Rect
from reportlab.lib.colors import HexColor

ROOT=Path(__file__).resolve().parent.parent
TASKS=("tworooms","reacher","pusht","cube")
NAMES=("TwoRoom","Reacher","Push-T","Cube")
COLOURS=("#28736b","#ba562f")


def panel(d,x,title,description,series,legend):
    d.add(String(x,270,title,fontName="Helvetica-Bold",fontSize=13))
    d.add(String(x,253,description,fontSize=8))
    for i,(colour,label) in enumerate(zip(COLOURS,legend)):
        d.add(Rect(x+110*i,233,9,9,fillColor=HexColor(colour),strokeColor=None))
        d.add(String(x+110*i+14,234,label,fontSize=8))
    chart=HorizontalBarChart()
    chart.x=x+54;chart.y=70;chart.width=155;chart.height=148
    # HorizontalBarChart orders categories bottom to top.
    chart.categoryAxis.categoryNames=list(reversed([f"{a} ({n})" for a,n in zip(NAMES,series[0][1])]))
    chart.data=[list(reversed([100*k/n if n else 0 for k,n in zip(*items)])) for items in series]
    chart.valueAxis.valueMin=0;chart.valueAxis.valueMax=100;chart.valueAxis.valueStep=25
    chart.valueAxis.labels.fontSize=7;chart.categoryAxis.labels.fontSize=7
    chart.barSpacing=1;chart.groupSpacing=5
    for i,c in enumerate(COLOURS):
        chart.bars[i].fillColor=HexColor(c);chart.bars[i].strokeColor=None
    chart.barLabelFormat="%.0f";chart.barLabels.fontSize=6
    d.add(chart)
    d.add(String(x+83,43,"Physical failures (%)",fontSize=8))


def run():
    natural=json.loads((ROOT/"timing/summary.json").read_text())["tasks"]
    panels=[json.loads((ROOT/k/"placement-summary.json").read_text())["tasks"] for k in ("timing","replication")]
    drawing=Drawing(750,337)
    drawing.add(String(18,310,"Can a successful action plan survive re-optimization?",fontName="Helvetica-Bold",fontSize=18))
    values=[([natural[t]["scores"]["score"][g][0] for t in TASKS],[natural[t]["scores"]["score"][g][1] for t in TASKS]) for g in ("low","high")]
    panel(drawing,18,"Natural reference plans","Prospective test on 192 unseen episodes.",values,("Lower score","Higher score"))
    for i,(name,items) in enumerate(zip(("Move the same wait","Independent replication"),panels)):
        values=[([items[t]["all"][side+"_failed"] for t in TASKS],[items[t]["all"]["eligible"] for t in TASKS]) for side in ("early","late")]
        panel(drawing,262+i*242,name,("Identical 20-step core and physical goal." if not i else "New episodes; proposal noise moves with the core."),values,("Wait at end","Wait at start"))
    drawing.add(String(18,17,"Parentheses give the denominator of each bar. Paired panels include only cases where both original schedules reached the same goal.",fontSize=8))
    renderPDF.drawToFile(drawing,str(ROOT/"replication/figure.pdf"))


if __name__=="__main__":
    run()
