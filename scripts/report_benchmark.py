"""Create an offline, interactive report from a verified benchmark run."""
import argparse
import html
import json
from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.offline import get_plotlyjs

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from coastaction.evaluation.benchmark import verify_benchmark
from coastaction.exports.records import digest
from coastaction.mission import load_mission

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("case",type=Path)
parser.add_argument("benchmark",type=Path)
args=parser.parse_args()
case=args.case.resolve();run=args.benchmark.resolve()
info=verify_benchmark(ROOT,case,run)
mission=load_mission(case/'mission.json')
df=pd.read_csv(run/"results.csv")
details=json.loads((run/"benchmark.json").read_text())
labels={"even_coverage":"Spread sites","highest_chlorophyll":"Highest chlorophyll","balanced":"Balanced"}
order=list(labels)
full_count=sum(info['partition_counts'].values());held_out=info['partition_counts']['held_out']
fig=make_subplots(rows=1,cols=2,subplot_titles=(f"Full demonstration area ({full_count} cells)",f"Held-out model cells ({held_out} cells)"))
colours={"even_coverage":"#8299a3","highest_chlorophyll":"#bc864c","balanced":"#147b88"}
for col,partition in enumerate(("full","held_out"),1):
    part=df[(df.partition==partition)&(df.scenario=="actual_forecast")].set_index("method")
    for method in order:
        r=part.loc[method]
        fig.add_trace(go.Bar(x=[labels[method]],y=[100*r.coverage_fraction],name=labels[method],
            marker_color=colours[method],showlegend=False,text=[f"{100*r.coverage_fraction:.1f}%"],
            textposition="outside",customdata=[[r.mean_nearest_visit_distance_m/1000,int(r.elevated_visit_count)]],
            hovertemplate=f"%{{x}}<br>Grid coverage: %{{y:.1f}}%<br>Mean distance: %{{customdata[0]:.2f}} km<br>Above threshold: %{{customdata[1]}} of {mission.constraints.sample_capacity}<extra></extra>"),row=1,col=col)
fig.update_layout(template="plotly_white",height=400,margin={"l":40,"r":30,"t":55,"b":75},
                  font={"family":"Arial","color":"#193c4a"},barmode="group")
fig.update_yaxes(title_text="Model-cell centres within 2 km (%)",rangemode="tozero")
data=df[(df.partition.isin(["full","held_out"])) & (df.scenario=="actual_forecast")].copy()
data["partition"]=data.partition.map({"full":"Full area","held_out":"Held-out cells"})
data["method"]=data.method.map(labels)
data["coverage_fraction"]=(data.coverage_fraction*100).map(lambda v:f"{v:.1f}%")
data["mean_nearest_visit_distance_m"]=(data.mean_nearest_visit_distance_m/1000).map(lambda v:f"{v:.2f} km")
table=data.rename(columns={"partition":"Area","method":"Approach","coverage_fraction":"Grid coverage",
    "mean_nearest_visit_distance_m":"Mean distance","elevated_visit_count":"Sites above threshold"})[
    ["Area","Approach","Grid coverage","Mean distance","Sites above threshold"]].to_html(index=False,classes="results",border=0)
ref=set(details["sensitivity"]["reference_plan"]["selected_site_ids"])
sensitivity=[]
for item in details["sensitivity"]["cases"]:
    plan=item["plan"]
    selected=set(plan.get("selected_site_ids",[]))
    sensitivity.append({"Change":item["change"].replace("_"," "),"Status":plan["status"],
                        "Sites retained":len(ref & selected),"Sites added":len(selected-ref),"Sites removed":len(ref-selected)})
sensitivity_table=pd.DataFrame(sensitivity).to_html(index=False,classes="results",border=0)
body=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CoastAction model-only benchmark</title><style>body{{font:16px Arial,sans-serif;color:#203b48;max-width:1100px;margin:2rem auto;padding:0 1.2rem;line-height:1.5}}
h1,h2{{color:#10374c}}.notice{{background:#f1f6f6;border-left:5px solid #147b88;padding:1rem}}.results{{border-collapse:collapse;width:100%}}
.results th,.results td{{border-bottom:1px solid #dce7e9;padding:.65rem;text-align:left}}th{{background:#eef4f4}}small{{color:#536c77}}</style></head><body>
<h1>CoastAction benchmark</h1><p>{html.escape(mission.region.name)} · model valid {mission.window.start:%d %B %Y} · {mission.constraints.sample_capacity} sites</p>
<p class="notice"><strong>What this measures:</strong> how three selection rules behave on one saved model day. These are model-grid proxies. The comparison does not establish field accuracy, time savings, safety or ecological benefit.</p>
<h2>Three approaches, same sampling limit</h2>{fig.to_html(full_html=False,include_plotlyjs=False)}{table}
<p><small>Grid coverage is the share of valid model-cell centres within 2 km of at least one selected site; it is not the fraction of water surveyed. Mean distance is the average distance from each valid model cell to its nearest selected site. Above-threshold means strictly above the whole area's 75th percentile, a relative rank rather than a bloom or health threshold.</small></p>
<h2>What was checked</h2><p>{info['evaluated_scenario_partitions']} scenario/area combinations generated {info['method_runs']} plans. The development partition contains {info['partition_counts']['development']} valid model cells and the held-out partition {info['partition_counts']['held_out']}. The same model day and area-wide threshold are shared, with no spatial buffer. The held-out partition is therefore not independent observation data.</p>
<p>The two impossible-constraint examples were rejected before planning. Completed plans with recorded constraint violations: {len(info['constraint_violations'])}; failed planning runs: {len(info['failures'])}. The source-disagreement fixture and the sample-update example are explicitly synthetic. The fixture appears only in the development partition. The planner uses model values and does not change its priority score in response to that fixture.</p>
<h2>Sensitivity in the development cells</h2><p>The table compares each changed setting with the four-site reference. A budget change naturally changes the number of sites. These are fixed stress checks, not estimates of general performance.</p>{sensitivity_table}
<p>With two simulated measurements, the adaptive update {'changes' if info['simulated_remaining_sites_changed'] else 'does not change'} the remaining proposed sites compared with the non-adaptive plan. This demonstrates software behavior only. There are not enough independently verified samples to compare prediction error or uncertainty coverage.</p>
<h2>Next evidence needed</h2><p>Independent quality-controlled chlorophyll measurements from a matching region, time and depth; forecast issue-time and assimilation checks; operator review of site access; and a timed comparison with a practitioner’s usual planning workflow.</p>
<p><small>Model: EU Copernicus Marine Service Information, Baltic Sea Biogeochemistry Analysis and Forecast, <a href="https://doi.org/10.48670/moi-00009">doi:10.48670/moi-00009</a>. Saved data and exact settings are in the project package. Benchmark ID: {html.escape(run.name)}.</small></p>
<script>{get_plotlyjs()}</script></body></html>'''
# The chart script must follow Plotly.js when used offline.
body=body.replace('<body>','<body><script>'+get_plotlyjs()+'</script>',1).replace('<script>'+get_plotlyjs()+'</script></body>','</body>')
output=run/"benchmark_report.html"
output.write_text(body,encoding="utf-8")
manifest=json.loads((run/"manifest.json").read_text())
manifest["artifacts_sha256"][output.name]=digest(output)
(run/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
verify_benchmark(ROOT,case,run)
print(output)
