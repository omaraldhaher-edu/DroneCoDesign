from pathlib import Path
import json
import gzip
import os
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

root = Path(os.getenv("TASK2DRONE_REPORT_ROOT","results/cave_live_v2"))
out = Path(os.getenv("TASK2DRONE_DELIVERY_DIR","presentation"))
out.mkdir(parents=True,exist_ok=True)
data = json.loads((root/"summary.json").read_text())
cases = {r["case"]:r for r in data["cases"]}
flight_path = next(root.glob("shaft_dark_*_training.json.gz"))
with gzip.open(flight_path,"rt") as f:
    trace = json.load(f)
trace_name = flight_path.name.removesuffix(".json.gz")
flight=trace["outcome"]
labels={"branch_bright":"Bright branch", "branch_dark":"Dark branch", "shaft_dark":"Dark shaft"}
sensors={"depth":"Active depth","depth_thermal":"Depth + thermal","lidar_2d":"2D lidar + RGB",
         "lidar_2d_thermal":"2D lidar + thermal","lidar_3d":"3D lidar + RGB","lidar_3d_thermal":"3D lidar + thermal"}
def key(caprow,case):
    w = caprow["winner"]
    if w is None:return None
    fs = case["reserved"][str(w["index"])]
    frame,bundle,compute = w["candidate"]["frame_id"].split("~")
    return {**w,"frame":frame.removeprefix("estimated_"),"sensor":sensors[bundle],"compute":compute,
            "held":sum(r["success"] for r in fs),"n":len(fs),"cap":caprow["budget_usd"]}
def lowest(c):
    return next((key(r,c) for r in c["budgets"] if r["winner"]),None)
first = {name:lowest(c) for name,c in cases.items()}
training=sum(r["native_training_runs"] for r in cases.values())
reserved=sum(r["reserved_native_runs"] for r in cases.values())
pilot = {k:flight[k] for k in ("time_s","energy_wh","depth_m","scans","plans","success","diagonal_segments","observed_cells")}
pilot["cap"]=trace["budget_usd"]
b=first["branch_bright"]; d=first["branch_dark"]; s=first["shaft_dark"]

def doc(title, subtitle):
    x=Document()
    sec=x.sections[0]
    sec.top_margin=Inches(.65); sec.bottom_margin=Inches(.65)
    sec.left_margin=Inches(.84); sec.right_margin=Inches(.84)
    st=x.styles["Normal"]
    st.font.name="Arial";st.font.size=Pt(10.5)
    st.paragraph_format.line_spacing=1.12;st.paragraph_format.space_after=Pt(7)
    for name, size in (("Title",26),("Heading 1",17),("Heading 2",13),("Caption",9)):
        st=x.styles[name];st.font.name="Arial";st.font.size=Pt(size)
        st.font.color.rgb=RGBColor.from_string("101B2B" if name=="Title" else "175765")
        st.paragraph_format.space_before=Pt(10 if name!="Title" else 0)
        st.paragraph_format.space_after=Pt(7)
        if name=="Title":
            for el in st.element.xpath("./w:pPr/w:pBdr"):el.getparent().remove(el)
    x.core_properties.title=title
    x.core_properties.author="Task2Drone project team"
    x.add_paragraph(title,"Title")
    x.add_paragraph(subtitle)
    return x

def sec(x, title, page=False):
    p=x.add_heading(title,1)
    p.paragraph_format.page_break_before=page

def para(x,t):x.add_paragraph(t)
def bullet(x,title,body):
    p=x.add_paragraph(style="List Bullet");p.add_run(title+". ").bold=True;p.add_run(body)

def fig(x, path, legend, width=6.6):
    x.add_picture(str(path),width=Inches(width))
    x.add_paragraph(legend,"Caption")

def table(x,headers,rows):
    t=x.add_table(rows=1,cols=len(headers))
    t.style="Light Shading Accent 1"
    for c,val in zip(t.rows[0].cells,headers):c.text=val
    for row in rows:
        for c,val in zip(t.add_row().cells,row):c.text=str(val)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_after=Pt(4)
                p.paragraph_format.space_before=Pt(4)
    header=OxmlElement("w:tblHeader");t.rows[0]._tr.get_or_add_trPr().append(header)

def fact(w):
    if w is None:return "No catalog design completed both training layouts at any tested budget."
    return (f"The first tested cap with a winner was ${w['cap']:,.0f}. "
            f"{w['sensor']} with {w['compute']} compute cost ${w['cost_usd']:,.2f} "
            f"and averaged {w['time_s']:.1f} s in training. The frozen build finished {w['held']}/{w['n']} reserved layouts.")

def source(x,t):
    p=x.add_paragraph();r=p.add_run(t);r.italic=True;r.font.size=Pt(9);r.font.color.rgb=RGBColor.from_string("506271")

brief=doc("Task2Drone team meeting brief","December 2, 2026   /   CMU 16-362")
para(brief,f"The native cave evaluator now flies from an unknown map using live onboard measurements. We checked all 324 catalog combinations in each of three conditions and executed {training:,} native training flights plus {reserved} reserved flights. The final deck embeds paired racing, delivery and shaft runs, with a flat cave branch in the appendix.")
sec(brief,"Results to discuss")
for name,w in first.items():bullet(brief,labels[name],fact(w))
bullet(brief,"Recorded shaft flight",f"The selected build descended {flight['depth_m']:.2f} m and flew for {flight['time_s']:.1f} s. The matched 2D lidar build reached the 85 s timeout without confirming the marker.")
sec(brief,"Team changes and speaking order")
bullet(brief,"Git", "The feature branch was current after pulling. Isk’s a38127a adds the expanded pace comparison. Alan’s 385e2c8 adds continuous-design searches with the cont_long and cont_big policies.")
bullet(brief,"Five minutes", "Assign the loaded race comparison, delivery energy trade-off and shaft sensor comparison. The 7 s, 10 s and 13 s clips are embedded. The flat branch and fleet plan are for Q&A.")
bullet(brief,"Limits to state", "Attitude and odometry are idealized, image recognition is modeled, and the cave envelope uses measured occupancy. The trajectory itself samples real-valued waypoints. Cooperative transport is the proposed follow-on.")
source(brief,"Evidence: results/cave_live_v2/summary.json, docs/cave_live_experiments.md, master_goal.md §16. Team branches are cited by commit.")
brief.save(out/"Task2Drone Meeting Brief.docx")

report=doc("Task2Drone project results","Final presentation companion   /   December 2, 2026   /   CMU 16-362")
para(report,"Task2Drone co-designs the vehicle and its flight behavior for a specific mission. The central result is that feasibility and performance depend on the goal, the sensing stack and the controller. Our latest experiment moves cave hardware ranking onto full native MuJoCo flights.")
sec(report,"Project evidence")
bullet(report,"Matched racing baseline","The 25-cell payload and gate sweep tried 27 builds per setting, with 32 controller and trajectory proposals per admitted build. Sixteen cells were feasible. Hardware selection saved a median 4.82% nominal time over the equally tuned fixed drone. The heavier and wider case selected a 7-inch motor and propeller pair.")
bullet(report,"Reliability","On 40 paired disturbance draws, the same 300 g racing build finished 7/40 at the original pace and 38/40 after retiming. Thirteen builds tied in training. The retimed fixed build finished 33/40.")
bullet(report,"Full delivery","MuJoCo simulated pickup, six ordered gates, drop and return. The 0.43 m winner completed the trip in 22.30 s versus 22.51 s for fixed hardware. At 0.50 m, the faster design consumed more estimated energy.")
bullet(report,"Learned control","Alan’s tuned winner ranked 12th of 14 completable designs under conditioned PPO. Fine-tuning the fixed hardware gave a 2.74 s nominal lap against 5.75 s with the tuned controller, and 12/12 MuJoCo verification laps. Compare speeds and completion within their stated protocols.")
sec(report,"Latest teammate studies")
para(report,"Isk’s newer 16-pace sweep finds a 0.416 s (9.5%) open-course gain from a $210 to $240 cap, plus a plateau from $240 to $300 across all four course conditions. Alan’s d030f2b reports continuous-variable design searches for speed, cost and energy under a common learned policy. For example, the cont_s1 20-lap speed choice averaged 2.699 s on completed evaluation cases and completed 40/41 cases, while the balanced choice averaged 3.070 s and 0.858 Wh/lap with 41/41 completions. Those continuous parameter designs have their own pricing and plant assumptions.")
source(report,"Sources: docs/joint_tuning_experiments.md, docs/reliable_hardware_experiments.md, docs/delivery_experiments.md, proposal_evaluation_summary.md at a38127a and RL RESULTS.md plus cont_s1_laps20 at d030f2b.")

sec(report,"Racing and delivery evidence",True)
fig(report,Path("results/joint_tuning_v1/payload_gap.png"),
    "Payload and opening sweep. Grey cells have no eligible build under the specified constraints.",5.2)
fig(report,Path("results/delivery_v1/delivery_0.43m.png"),
    "Native delivery at a 0.43 m opening. Payload state changes at pickup and drop.",5.55)
source(report,"Sources: results/joint_tuning_v1 and results/delivery_v1. Baseline and selected hardware use equal tuning budgets.")

sec(report,"Live cave experiment",True)
para(report,"The MuJoCo cave contains oblique tunnels, an upper side branch, a sloping shaft and lower dead ends. Geometry is seeded before flight. The entry pose is available at initialization. The planner starts with unknown occupancy and receives range rays, delayed imager bearings, and estimated pose. The imager detects a modeled warm marker using field of view and occlusion. Native collision and return scoring have access to simulator truth.")
para(report,"The onboard planner scores continuous viewpoints using reachability, coverage, novelty and recent bearings. It fits bounded quintic trajectories through them and checks the measured clearance envelope. Range acquisition continues during every leg. The planner issues a new leg at a settled viewpoint. A recorded breadcrumb route supports the return. A 2D scanning design operates in a flight plane, while active-depth and 3D lidar designs can change altitude.")
para(report,f"The catalog covers three propulsion pairs, three batteries, three frames, six sensing bundles and two onboard compute tiers. We checked all 324 combinations per condition. Every admitted build received two behavior settings and two matched training layouts. A common behavior had to finish both. The {training:,} training launches and {reserved} frozen reserved launches are separately archived. Search algorithm replays use the measured table with equal logical query caps.")
trows=[]
for name,c in cases.items():
    for row in c["budgets"]:
        w=key(row,c)
        trows.append([labels[name],f"${row['budget_usd']:,.0f}",
                      f"{w['sensor']} ({w['compute']})" if w else "No feasible build",
                      f"{w['time_s']:.1f}" if w else "—",f"{w['held']}/{w['n']}" if w else "—"])
table(report,["Case","Cap","Fastest training build","Time (s)","Reserved"],trows)
source(report,"Budget winners use mean mission time among builds with a common 2/2 training behavior. Reserved completion is reported on the frozen build and behavior. Repeated entries reuse the same evaluation.")

sec(report,"Flight and budget results",True)
fig(report,root/"budget_results.png","Figure 1. Best observed native training time by budget, with frozen reserved completion.",6.25)
for name,w in first.items():
    description = fact(w)
    if w is not None:
        h = w["candidate"]
        prop = {"emax_2207_1700_hq5543":"2207 1700 KV with HQ5.5×4.3",
                "emax_2207_1900_dal5046":"2207 1900 KV with DAL5046",
                "emax_2807_1300_hq743":"2807 1300 KV with HQ743"}[h["propulsion_pair_id"]]
        description += f" Build: {prop}, {h['battery_id'].split('_')[1]} mAh, {w['frame']} frame."
    bullet(report,labels[name],description)
fig(report,root/f"{trace_name}_route.png","Figure 2. Projection of the executed shaft flight and its online command. Shaded areas show the cave to the reader.",6.4)
para(report,f"The displayed flight at a ${trace['budget_usd']:,.0f} spending cap used {flight['scans']} received sensor frames and {flight['plans']} replanned legs. It travelled {flight['distance_m']:.1f} m in {flight['time_s']:.1f} s, descended {flight['depth_m']:.2f} m, and used {flight['energy_wh']:.2f} estimated Wh. Marker confirmation and return are recorded as separate events.")
source(report,"Source: results/cave_live_v2/summary.json and the compressed training trace. Figure 2 terrain projection is an audience overlay.")

sec(report,"FPV and experimental limits",True)
fig(report,root/f"{trace_name}.png","Figure 3. Lit body-camera view and the estimated range returns that fed the online map.",6.35)
evo_path=Path("results/cave_live_evolution_v2/summary.json")
if evo_path.is_file():
    evo=json.loads(evo_path.read_text())
    w=evo["best"]
    if w is not None:
        para(report,f"A separate live evolutionary run evaluated {evo['hardware_proposals']} hardware proposals and launched {evo['native_flights']} new flights. At the $1,250 shaft cap its best design averaged {w['results'][0]['metrics']['time_s']:.2f} s on the two common training layouts.")
para(report,"This is simulated onboard sensing. Rays use native collision geometry and a reduced device sampling pattern. Thermal/RGB recognition is represented by a noisy bearing and angular-size confirmation, with a hard light threshold for fixed RGB. The FPV lamp is for display. Attitude and rate are idealized and velocity odometry has a seed-dependent bias. The experiment does not measure raw camera SLAM, battery performance in flight, or physical sensor performance.")
para(report,"The seeded tunnel geometry is discretized for MuJoCo collision, and occupancy is retained in cells. The commanded trajectory is continuous in metres. The planner checks the measured map at the start of each leg and uses native contact scoring throughout. It can stop at a deliberate viewpoint for new planning. Results depend on this finite catalog, the two tested behavior settings and the reserved layouts.")
sec(report,"Proposed fleet experiments")
para(report,"First verify a two-carrier plant with rigid and cable-supported shared loads. Test symmetric and asymmetric load sharing, cable slack, airframe and cargo contact and disturbed flight. Then add a hidden bottleneck. Compare equal-cost teams using staged scouting before pickup or a third drone when both carriers must lift continuously. Compare homogeneous, assigned and flexible roles with communication held fixed, then turn communication off. Score safe delivery and return, energy, payload motion and each drone’s role, using independent layouts.")
source(report,"Protocol: docs/multi_drone_experiment_protocol.md. The shared-load plant and fleet trials are proposed research.")

sec(report,"Five-minute presentation notes",True)
for t,body in [
("0:00–0:18","Open on choosing hardware and flight behavior for the mission."),
("0:18–0:42","Trace the interface. State the equal inner tuning budget."),
("0:42–1:08","Use the payload and gate map. Give the 4.82% median and point to the 300 g cell."),
("1:08–1:37","Play the 7 s race. Both clear the gates. Compare 4.07 s and 5.75 s."),
("1:37–2:06","Compare 7/40 and 38/40 completions for one build after retiming."),
("2:06–2:35","Show Alan’s 5.75 s and 2.74 s result on the fixed build. Distinguish JAX evaluation and MuJoCo checks."),
("2:35–3:14","Play the 10 s delivery. The speed winner saves 0.99 s and uses 53% more estimated energy."),
("3:14–3:44","Introduce the initially unknown cave and compare the sensing stacks at each tested cap."),
("3:44–4:37","Play the 13.2 s shaft pair. The depth build returns in 38.1 s. The 2D build times out at 85 s."),
("4:37–5:00","Close on the joint design lesson. Name the broader cave and shared-load experiments."),
]:bullet(report,t,body)
para(report,"Q&A: Use the flat-branch clip for the matched 5-inch and 7-inch frame comparison (27.07 s and 41.30 s), or the static route figure for the shaft. Keep the standalone MP4s open as playback backups.")
sec(report,"Reproduce and find the data")
para(report,"Use python -m task2drone.cave_live_study with a new output directory and a worker count appropriate for your machine. Then use python -m task2drone.cave_live_report with the study directory, case, cap and split. The native video option needs a graphics-enabled session. The study archive includes stage and failure codes, per-flight seed pairs, software versions and generating-source hashes.")
source(report,"Start with master_goal.md §16, docs/cave_live_experiments.md, and docs/multi_drone_experiment_protocol.md. Earlier racing, delivery and cave surrogate results remain available in results/.")
report.save(out/"Task2Drone Results and Presentation Notes.docx")
