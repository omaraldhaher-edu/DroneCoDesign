import fs from "node:fs/promises";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {batch} from "./results_slides.mjs";

const root = process.cwd();
const build = path.join(root, "build/comparison_presentation");
const artifactModule = pathToFileURL(path.join(process.env.ARTIFACT_TOOL_MODULES, "@oai/artifact-tool/dist/artifact_tool.mjs"));
const {Presentation, PresentationFile} = await import(artifactModule.href);
const p = Presentation.create({slideSize:{width:1280,height:720}});
const s = p.slides.add({width:1280,height:720});
const ink = "#152438", muted = "#4C6074", teal = "#007F8B";

function text(slide, content, left, top, width, height, size, color, bold=false) {
  const box = slide.shapes.add({geometry:"textbox",position:{left,top,width,height}});
  box.text = content;
  box.text.style = {
    typeface:"Arial",fontSize:String(Math.round(size*1.5)/2)+"pt",color,bold,
    insets:{left:0,right:0,top:0,bottom:0},verticalAlignment:"middle"
  };
  return box;
}
async function image(slide, file, left, top, width, height) {
  const blob = new Uint8Array(await fs.readFile(path.join(build, file)));
  slide.images.add({blob,contentType:"image/png",position:{left,top,width,height}});
}

s.background.fill = "#101B2B";
text(s,"CMU 16-362   /   Mobile Robot Algorithms Laboratory",64,65,1152,36,23,"#9DDCE4",true);
text(s,"Task-driven\ndrone co-design",64,180,580,182,70,"#F4F9FF",true);
text(s,"Hardware and flight behavior optimized\nfor the same mission",67,398,560,95,29,"#D1DDEB");
text(s,"Task2Drone  /  Final project",67,628,530,32,20,"#9DDCE4");
await image(s,"cover_fpv.png",675,194,550,347);
text(s,"Native body camera near the inspection marker",677,551,548,28,17,"#9DDCE4");

for(let part=1;part<=4;part++) {
  await batch({presentation:p,input:{root,part,readImage:async file=>new Uint8Array(await fs.readFile(file))}});
}

const notes = new Map([
  [1, `0:00–0:18 | 18 seconds
A racing drone, a payload carrier and a cave explorer work under different constraints. We built Task2Drone to choose hardware and flight behavior together. I’ll show what that changed in three paired flights.
Source: master_goal.md. Cover: native body camera near the shaft marker, with a display lamp.`],
  [2, `0:18–0:42 | 24 seconds
The mission sets the budget, payload, clearance and scoring objective. The outer optimizer proposes compatible parts. Each build gets the same inner tuning budget to find its path, pace and control. The simulator scores completion, time and estimated energy. Exhaustive search gives us a reference within our finite catalog.
Sources: master_goal.md, docs/simulator_contract.md, docs/joint_tuning_experiments.md.`],
  [3, `0:42–1:08 | 26 seconds
Sixteen of twenty-five payload and opening settings had a feasible build. The best prop diameter changed with the mission. Across feasible comparisons, choosing the hardware saved a median 4.82 percent in nominal lap time against an equally tuned fixed drone. Let’s look at the half-metre, 300-gram cell.
Source: docs/joint_tuning_experiments.md, results/joint_tuning_v1/payload_gap.png. The nine dashes record infeasibility within the tested catalog and constraints.`],
  [4, `1:37–2:06 | 29 seconds
Under the same forty simulated disturbances, the race winner completed seven at its original pace and thirty-eight after retiming. The independently retimed fixed build completed thirty-three. In this experiment the biggest reliability gain came from changing the pace. Thirteen builds tied on training completion, so the exact hardware ranking is uncertain.
Sources: docs/reliable_hardware_experiments.md, results/reliable_hardware_v1/holdout_summary.json.`],
  [5, `2:06–2:35 | 29 seconds
Alan trained a reinforcement learning policy conditioned on the drone. With the fixed hardware the mean nominal lap fell from 5.75 to 2.74 seconds. The policy finished twelve of twelve separate MuJoCo checks. It also changed the hardware ranking. That is why controller and build need to be evaluated together.
Source: Alan’s origin/rl-inner-loop d030f2b, docs/rl_inner_loop/RESULTS.md. JAX evaluation and native checks are distinct. The newer 385e2c8 continuous-design experiments used a separate protocol.`],
  [6, `3:14–3:44 | 30 seconds
The next drone starts with an unknown map. It plans continuous trajectories from delivered simulated measurements. The bright branch can use 2D lidar and RGB. For the dark branch the winner switches to thermal recognition. For the deeper shaft, the winner also switches to depth ranging. The final column gives results on four fresh geometry and sensor-noise draws.
Source: master_goal.md §16, docs/cave_live_experiments.md, results/cave_live_v2/summary.json.`],
  [7, `Q&A only. Still route and altitude plots for the timed shaft comparison if playback is unavailable.
The selected drone descended 4.06 metres, confirmed the marker and returned in 38.105 seconds. The rendered walls are an audience overlay. Its metric trajectory is generated onboard from the observed map, with no preset waypoints.
Source: results/cave_live_v2/shaft_dark_1250_training.json.gz and docs/cave_live_experiments.md.`],
  [8, `4:37–5:00 | 23 seconds
Race pace, delivery energy and cave sensing all changed which drone was a good fit. We can now run those comparisons through one co-design loop. Next we want broader cave layouts and a shared-load baseline, then to test whether scouting improves delivery under an equal fleet budget. Thank you.
Sources: master_goal.md and docs/multi_drone_experiment_protocol.md. Fleet experiments are proposed.`],
]);
for (const [index, note] of notes) p.slides.items[index-1].speakerNotes.text = note;

async function video({name,title,sub,line,foot,notes}) {
  const slide = p.slides.add({width:1280,height:720});
  slide.background.fill = "#F3F7FA";
  text(slide,title,60,36,1160,69,45,ink,true).name = "Title";
  text(slide,sub,62,109,1156,44,24,muted).name = "Subtitle";
  await image(slide,name+".png",60,170,1160,401.54);
  text(slide,line,63,581,1154,43,27,teal,true);
  text(slide,foot,63,649,1154,43,18,muted);
  slide.speakerNotes.text = notes;
}

await video({
  name:"gate_race",
  title:"A different build won the loaded gate race",
  sub:"Same 300 g payload, 0.50 m opening and 32-proposal tuning budget",
  line:"4.07 s co-designed     •     5.75 s fixed hardware",
  foot:"Click the video to play   •   7 s at real time   •   clocks start at the first gate",
  notes:`1:08–1:37 | 29 seconds
Click the video and let both runs finish (7 seconds). On the left is the fastest tested build in this sweep cell, with a 1700 KV motor and 5.5-inch prop. The equally tuned fixed build on the right also clears all the gates. The left finishes 1.69 seconds earlier.
Source: results/joint_tuning_v1/winners/payload_0.3_gap_0.5/best_flight.json and presentation/evidence/race_fixed.json. Both playbacks start at the first gate crossing. Estimated lap energy was 1.44 Wh versus 0.81 Wh. Standalone fallback: clips/gate_race.mp4.`
});
await video({
  name:"payload_delivery",
  title:"The faster delivery used more energy",
  sub:"Same cargo, same course and the same three-pace tuning protocol",
  line:"0.99 s faster     •     53% more estimated energy",
  foot:"Click the video to play   •   10 s at 2.5×   •   gold cube shows attached cargo",
  notes:`2:35–3:14 | 39 seconds
Click the video (10 seconds). This mission requires picking up the 300-gram payload, clearing all six gates, dropping it, and returning home. Both finish. The fastest tested build finishes in 21.36 seconds using 2.34 watt-hours. The fixed build takes 22.35 seconds and uses 1.53 watt-hours. That means an energy-first objective could favor the fixed build.
Source: results/delivery_v1/winner_0.5m.json.gz, fixed_0.5m.json.gz, docs/delivery_experiments.md. Native view reconstructs archived position and attitude. Standalone fallback: clips/payload_delivery.mp4.`
});
await video({
  name:"dark_shaft",
  title:"Depth sensing enabled the shaft descent",
  sub:"Same dark cave, motor, battery, frame, compute and controller setting",
  line:"Depth + thermal returned     •     2D lidar + thermal timed out",
  foot:"Click the video to play   •   13.2 s at 7×   •   body-camera lamp is for display",
  notes:`3:44–4:37 | 53 seconds
Click the video (13.2 seconds). The body camera shows the cave and the adjacent panel shows actual simulated ranging returns. The drone uses those measurements to choose where to explore and forms its own continuous path. The left drone descends 4.06 metres, confirms the marker and returns in 38.1 seconds. The planar lidar build on the right stays near entry altitude and reaches the 85-second limit without confirmation. Only the ranging hardware changes in this pair. The 2D alternative also failed the other training layout at both tested controller settings. On the reserved draws the selected depth build finished three of four.
Source: results/cave_live_v2/trials.jsonl.gz, rows 109 and 113 in shaft_dark, layout seed 0 and observation seed 0. Standalone fallback: clips/dark_shaft.mp4. The Q&A route slide gives a static backup.`
});
await video({
  name:"dark_branch",
  title:"A smaller frame finished the branch sooner",
  sub:"Same dark branch, controller and 2D lidar plus thermal sensor stack",
  line:"27.07 s with a 5-inch frame     •     41.30 s with a 7-inch frame",
  foot:"Click the video to play   •   11.4 s at 4×   •   body-camera lamp is for display",
  notes:`Q&A only. Click the video (11.4 seconds). Both platforms completed the branch. Only the modeled frame changes. The 5-inch winner averaged 29.18 seconds across the two training seeds and completed all four reserved layouts. The tested 7-inch alternative averaged 42.71 seconds at the same behavior on the two training seeds. This clip shows one matched seed and uses the same 2D plus thermal sensing stack on both sides.
Source: results/cave_live_v2/trials.jsonl.gz, rows 5 and 29 in branch_dark, layout seed 0 and observation seed 0. Standalone fallback: clips/dark_branch.mp4.`
});

const draft = path.join(build,"Draft.pptx");
await (await PresentationFile.exportPptx(p)).save(draft);
console.log(`Wrote ${draft} with ${p.slides.items.length} slides`);
