const results = "results/";
const C={ink:"#152438",muted:"#4C6074",teal:"#007F8B",blue:"#335A84",gray:"#8899AC",light:"#F3F7FA",white:"#FFFFFF",dark:"#101B2B",cyan:"#9DDCE4"};
const P=(left,top,width,height)=>({left,top,width,height});
const pt=px=>String(Math.round(px*1.5)/2)+"pt";
function text(s,str,x,y,w,h,size=27,color=C.ink,bold=false) {
  const b=s.shapes.add({geometry:"textbox",position:P(x,y,w,h)});
  b.text=str;
  b.text.style={typeface:"Arial",fontSize:pt(size),color,bold,verticalAlignment:"middle",insets:{top:0,bottom:0,left:0,right:0}};
  return b;
}
function slide(p,title,sub,foot,notes) {
  const s=p.slides.add({width:1280,height:720});
  s.background.fill=C.light;
  text(s,title,60,36,1160,69,45,C.ink,true).name="Title";
  if(sub) text(s,sub.replace(/[.]$/,""),62,108,1156,52,24,C.muted).name="Subtitle";
  if(foot) text(s,foot,62,665,1156,33,16,C.muted);
  s.speakerNotes.text=notes;
  return s;
}
async function image(s,root,path,x,y,w,h,readImage) {
  const absolute=root+"/"+path;
  const source=readImage?{blob:await readImage(absolute),contentType:"image/png"}:{path:absolute};
  s.images.add({...source,position:P(x,y,w,h),fit:"contain"});
}
function item(s,label,body,x,y,w) {
  text(s,label,x,y,w,34,25,C.teal,true);
  text(s,body,x,y+40,w,63,23,C.ink);
}
function stat(s,num,label,x,y,w) {
  text(s,num,x,y,w,69,62,C.teal,true);
  text(s,label,x,y+73,w,58,22,C.ink);
}
function table(s,values,widths,x,y,w,h) {
  const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,columnWidths:widths,values});
  t.styleOptions={headerRow:false,bandedRows:false};
  t.borders.assign({style:"solid",fill:"#DBE5ED",width:1});
  for(let r=0;r<values.length;r++) for(let c=0;c<values[0].length;c++) {
    const cell=t.getCell(r,c);
    cell.fill=r===0?C.dark:r%2===0?"#EDF3F7":C.white;
    cell.text.style={typeface:"Arial",fontSize:"16pt",color:r===0?C.white:C.ink,bold:r===0||c===0,verticalAlignment:"middle"};
  }
  return t;
}
function chart(s,categories,series,maximum,x,y,w,h,fmt="0") {
  const label={fontSize:"13pt",typeface:"Arial",color:C.ink};
  return s.charts.add("bar",{position:P(x,y,w,h),categories,
    series:series.map(([name,values,fill])=>({name,values,fill,valuesFormatCode:fmt})),
    hasLegend:series.length>1,legend:{position:"bottom",textStyle:label},
    barOptions:{direction:"column",grouping:"clustered",gapWidth:80},
    xAxis:{textStyle:label},yAxis:{min:0,max:maximum,textStyle:label,numberFormatCode:fmt},
    dataLabels:{showValue:true,position:"outEnd",textStyle:{...label,bold:true},numberFormatCode:fmt},
    chartFill:C.white,plotAreaFill:C.white
  });
}
export async function batch({presentation:p,input:{root,part,readImage}}) {
 let s;
 if(part===1) {
  s=slide(p,"How the co-design loop works","One interface connects the catalog search to each simulator.","Source: master_goal.md and docs/simulator_contract.md",
`0:25–1:00 | 35 seconds
The mission specifies payload, opening, budget and objective. Our exhaustive and evolutionary searches choose compatible motors and propellers, batteries and frames. The builder resolves the physical vehicle. Each eligible build gets the same budget to tune its trajectory, pace and controller. The simulator returns completion, time, estimated energy and failure reasons. That interface supports different controllers and missions with the same catalog search.
Sources: master_goal.md, docs/simulator_contract.md, docs/joint_tuning_experiments.md.`);
  const columns=[["MISSION","Payload, opening,\nbudget and objective"],["HARDWARE SEARCH","Motor and propeller,\nbattery and frame"],["INNER OPTIMIZER","Tune path, pace and\ncontroller per build"],["SIMULATION","Completion, time,\nenergy and failures"]];
  columns.forEach(([a,b],i)=>{const x=62+i*296;text(s,a,x,222,260,48,23,C.teal,true);text(s,b,x,276,265,92,27);if(i<3)text(s,"→",x+252,218,38,62,31,C.gray);});
  text(s,"The simulator’s scores guide the next hardware evaluation.",62,448,1150,49,32,C.ink,true);
  text(s,"Exhaustive enumeration supplies the reference on a finite catalog.",62,509,1145,55,25,C.muted);
  s=slide(p,"Payload and opening changed the winning build","25 mission settings, 27 catalog builds, equal controller tuning per eligible build.","Source: joint_tuning_v1. Cells without a winner failed the tested catalog and constraints.",
`1:00–1:40 | 40 seconds
Sixteen of twenty-five settings had a feasible build. The nine empty cells show where the catalog and constraints ruled out all builds. Against an equally tuned fixed drone, hardware selection saved a median 4.82 percent in nominal lap time. At 300 grams and a half-meter opening, a 5.5-inch propeller won. At 600 grams with a wider opening, a 7-inch pair won. We also completed pickup, delivery and return through a 43-centimeter opening.
Sources: docs/joint_tuning_experiments.md, results/joint_tuning_v1/payload_gap.png, docs/delivery_experiments.md.`);
  text(s,"Winning propeller diameter by payload and opening",62,168,797,36,24,C.ink,true);
  const grid=[["Payload", "0.30 m", "0.35 m", "0.43 m", "0.50 m", "0.70 m"], ["0.0 kg", "—", "5.0 in", "5.0 in", "5.0 in", "5.0 in"], ["0.3 kg", "—", "5.0 in", "5.5 in", "5.5 in", "5.0 in"], ["0.6 kg", "—", "5.0 in", "5.0 in", "5.0 in", "7.0 in"], ["0.8 kg", "—", "5.0 in", "5.0 in", "5.0 in", "5.0 in"], ["1.0 kg", "—", "—", "—", "—", "—"]];
  const heat=table(s,grid,[146,123,123,123,123,123],62,211,761,329);
  const heatColors={"5.0 in":"#D1E9F5","5.5 in":"#FDE5C7","7.0 in":"#CDE9DB","—":"#E3E8EE"};
  for(let row=1;row<grid.length;row++) for(let col=1;col<grid[0].length;col++)
    heat.getCell(row,col).fill=heatColors[grid[row][col]];
  text(s,"Dash: no feasible build in the tested catalog",64,568,741,40,20,C.muted);
  stat(s,"4.82%","median nominal lap-time gain\nvs. equally tuned fixed hardware",865,201,354);
  stat(s,"16 / 25","mission settings with\na feasible catalog build",865,375,354);
  text(s,"32 tuning proposals per eligible build",867,548,340,58,21,C.muted);
  s=slide(p,"The same drone finished 31 more races","300 g payload, 0.50 m opening. Frozen plans on the same 40 fresh disturbance draws.","Source: reliability study, feed72e. Completion and performance use simulated disturbances.",
`1:40–2:20 | 40 seconds
Under simulated disturbances, the nominal winner finished seven of forty fresh trials. The same build finished thirty-eight when we increased its target lap time from four to eight seconds. The retimed fixed baseline finished thirty-three. On the seven shared finishes, the slower version saved a median 0.73 watt-hours of estimated energy. Thirteen builds tied for the highest training score, leaving the hardware ranking uncertain. The large gain came from changing the pace.
Source: docs/reliable_hardware_experiments.md and results/reliable_hardware_v1/holdout_summary.json. Target paces differ from measured lap times.`);
  chart(s,["Original pace","Trained pace","Trained fixed build"],[["Completions",[7,38,33],C.teal]],44,61,186,758,425);
  item(s,"Same build, two paces","4 s original target\n8 s trained target",858,219,345);
  item(s,"Selection uncertainty","13 of 20 eligible builds tied\nfor the best training score.",858,389,351);
 }
 if(part===2) {
  s=slide(p,"The learned controller reordered the builds","Alan’s conditioned PPO and fine-tuning on the 300 g race","Source: rl-inner-loop at d030f2b. JAX policy evaluation and separate MuJoCo transfer checks.",
`2:20–3:05 | 45 seconds
Alan trained a reinforcement learning policy conditioned on the drone design. On fixed hardware, fine-tuning reduced the mean nominal lap from 5.75 to 2.74 seconds. The two seeds finished seventy-nine of eighty held-out JAX laps and twelve of twelve MuJoCo checks, including two nominal laps. The tuned controller’s winner ranked twelfth of fourteen builds under conditioned PPO. The fixed build joined the tied leading group. Energy and equal training compute are open comparisons.
Sources: origin/rl-inner-loop, d030f2b, docs/rl_inner_loop/RESULTS.md and results/comparison.md. The charged sample counts and disturbance protocols differ across controller comparisons. Use the 5.754 s nominal tuned time as the speed comparator.`);
  chart(s,["Tuned controller","Fine-tuned PPO"],[["Nominal lap time (s)",[5.75,2.74],C.teal]],7,61,184,712,433,"0.00");
  item(s,"Fixed build in MuJoCo","12 / 12 verification laps",813,218,398);
  item(s,"Hardware ranking changed","Tuned winner ranked 12th of 14\nunder the conditioned policy.",813,350,400);
  text(s,"Chart compares nominal lap time (s) on the fixed build.",69,613,768,29,18,C.muted);

  s=slide(p,"Lighting and depth changed the sensing stack",
    "324 builds screened per condition, admitted builds flown in MuJoCo",
    "Source: cave_live_v2. First tested cost cap with a common 2/2 training behavior.",
    `3:05–3:45 | 40 seconds
We started each flight with an unknown map. The drone planned continuous trajectories from simulated range and bearing measurements. The bright branch could use 2D lidar and RGB. Darkness required thermal recognition in our model. The deeper shaft also needed a ranging system that could guide a descent. These are the first cost caps that produced a training winner. The last column shows frozen tests on four new geometry and noise draws.
Sources: master_goal.md §16, results/cave_live_v2/summary.json, docs/cave_live_experiments.md.`);
  table(s,[["Cave condition", "First feasible cap", "Selected sensing", "Reserved"], ["Bright branch", "$450", "2D lidar + RGB", "4/4"], ["Dark branch", "$800", "2D lidar + thermal", "4/4"], ["Dark shaft", "$1,250", "Depth + thermal", "3/4"]],
    [285,210,405,258],61,200,1158,275);
  stat(s,"1,920","native training flights",62,500,445);
  stat(s,"48","frozen reserved flights",685,500,430);
  s=slide(p,"The drone explored and returned from the shaft",
    "MuJoCo flight from an unknown map, with continuous onboard trajectory choices",
    "Source: cave_live_v2. Audience overlay shows the terrain. The planner received sensor readings.",
    `3:45–4:30 | 45 seconds
This is the executed flight and its onboard command. The drone descends 4.1 metres through oblique tunnels, confirms the marker, and returns to the entry. It chooses the next continuous leg from the measured map. There are no preset flight waypoints. The demo pairs the review camera with the range returns used onboard. Reserve eight seconds for the excerpt. Use this route plot if playback fails.
Demo: Task2Drone Native Cave Clip.mp4. Source: results/cave_live_v2/shaft_dark_1250_training.json.gz.`);
  await image(s,root,results+"cave_live_v2/shaft_dark_1250_training_route.png",51,181,820,429,readImage);
  stat(s,"4.06 m","maximum descent",889,218,330);
  stat(s,"38.1 s","inspect and return",889,381,330);

 }
 if(part===3) {
  s=slide(p,"Evaluate the build and controller together","Evidence from racing, delivery and cave inspection.","Simulation project, CMU 16-362",
`4:30–5:00 | 30 seconds
Our experiments show that the best hardware depends on the task and controller. Native cave flights show how sensing and clearance change the build. Next, test broader layouts and stronger odometry errors, then ask whether a scout helps a team deliver a shared load. Thank you.
Source: master_goal.md, especially architecture, readiness gates and next cave experiments. The future experiments on this slide are proposals.`);
  item(s,"Racing","Same tuning budget shows modest median hardware gain.\nPace and learned control change the decision.",63,187,1107);
  item(s,"Cave inspection","The closed sensor loop selects different sensing stacks\nas light and vertical access change.",63,318,1112);
  item(s,"Next experiment","Validate broader cave geometry and estimate drift. Then\ncompare equal-cost carrier and scout teams.",63,449,1110);
  s=slide(p,"Backup: complete 300 g delivery","Pickup dwell, six ordered gates, drop dwell and return hover in MuJoCo.","Source: delivery_v1. The same transferred-plan and three-pace protocol applied to the fixed build.",
`Q&A only.
The 0.43 m winner completed the trip in 22.302 s at 1.536 Wh versus 22.514 s and 1.714 Wh for the fixed drone. At 0.50 m, the winner was 21.360 s at 2.340 Wh versus 22.354 s and 1.532 Wh for fixed hardware. This shows a time versus energy trade-off. Both frozen plans missed the 0.41 m holdout. Centered rigid cargo is attached at pickup and detached at delivery with consistent mass and inertia. The motion model assumes impulse-free handoffs. Source: docs/delivery_experiments.md.`);
  await image(s,root,results+"delivery_v1/delivery_0.43m.png",51,170,790,470,readImage);
  stat(s,"22.30 s","winning complete trip\nthrough 0.43 m opening",856,210,360);
  item(s,"Tight fit","Both tested plans missed\nthe 0.41 m holdout.",857,390,350);
  s=slide(p,"Backup: what a larger budget bought","Best open-course lap by spending cap across 16 common paces","Source: proposal_evaluation_summary.md, robustness-study at a38127a.",
`Q&A only.
In Isk’s expanded pace search, the winning open-course times were 4.399 seconds at $210 and 3.984 seconds at $240 and $300. On the other three tested course or load conditions the 240-to-300 increase saved no time under the initial pace grid. Fine retiming shrank the open-course advantage of the relevant higher-priced battery build from 31 percent to 4 percent. This result is sensitive to inner search resolution. In the joint sweep, four 96-proposal checks still improved on some 32-proposal choices by up to 18.1 percent. Sources: origin/robustness-study, docs/proposal_evaluation_summary.md and docs/joint_tuning_experiments.md.`);
  chart(s,["$210","$240","$300"],[["Best open-course lap (s)",[4.399,3.984,3.984],C.teal]],7,61,182,763,431,"0.000");
  item(s,"Diminishing returns","Other tested conditions saved\n0 s from $240 to $300.",856,213,358);
  item(s,"Inner search matters","The wider pace sweep found\na 9.5% open-course gain at $240.",856,388,358);
 }
 if(part===4) {

  s=slide(p,"Backup: what the drone sees",
    "Body camera and the latest delivered range returns",
    "The display lamp makes the body camera readable. Range points came from the actual simulated stream.",
    `Q&A only.
A native ray cast supplies noisy depth or lidar ranges. A latency queue models the installed compute. The controller integrates a simulated body velocimeter with ideal attitude and rate measurements. The thermal and RGB detectors are modeled bearings and an angular-size proxy. Truth geometry is used for acquisition and scoring. The return stop is triggered by estimated pose and velocity. The held-out layouts perturb known topologies.
Sources: docs/cave_live_experiments.md and results/cave_live_v2/summary.json.`);
  await image(s,root,results+"cave_live_v2/shaft_dark_1250_training.png",64,171,876,440,readImage);
  item(s,"At entry","Unknown occupancy",961,214,245);
  item(s,"During flight","Measured clearance\nand C2 trajectories",961,367,248);
  s=slide(p,"Backup: proposed cave and fleet experiments","Extend the native single-drone evaluator to coupled payloads","Research plan based on master_goal.md §13 and docs/research_roadmap.md.",
`Q&A only.
Start the drone with its entry pose and task only, and log its depth or lidar view, estimated map and actual first-person camera separately. Build a procedural cave with sloped shafts, non-grid-aligned branches, dead ends, tunnels and an occluded warm marker. Preserve truth geometry for scoring and sensor simulation. Use frozen candidates, matched search budgets and reserved layouts to quantify coverage, return rate, time, contact and energy. For multi-drone experiments, establish a two-carrier load-sharing control baseline with cable dynamics. Then test a staged scout or an optional third scout in unknown routes. Give all methods a common fleet cost and communication budget. Compare homogeneous, assigned-role and flexible-role teams, then ablate communication. A scout is a hypothesis. If two drones must lift continuously, two carriers cannot simultaneously spare one scout.`);
  item(s,"Cave exploration","Reserve different cave topologies and model larger odometry drift.\nMeasure safe return and coverage under dropout.",62,186,1153);
  item(s,"Cooperative transport","Model cable loads, load sharing and collision checks first.\nCompare equal-cost teams on shared payload missions.",62,320,1153);
  item(s,"Test the value of scouting","Compare preassigned roles and flexible roles across reserved\nlayouts. Remove communication as a control.",62,454,1153);
 }
 return {slideCount:p.slides.items.length};
}
