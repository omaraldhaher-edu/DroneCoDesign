import fs from "node:fs/promises";
import path from "node:path";
import {pathToFileURL} from "node:url";

const workspaceDir = process.cwd();
const build = path.join(workspaceDir, "build/comparison_presentation");
const tools = process.env.PRESENTATION_TOOLS;
const {finalizePresentation} = await import(pathToFileURL(path.join(tools,"artifact_tool_utils.mjs")).href);
const tableSlides = [3,6];
await fs.mkdir(path.join(build,"staging"), {recursive:true});
await finalizePresentation({
  workspaceDir,
  candidatePath:path.join(build,"Draft.pptx"),
  finalPath:path.join(build,"staging","Editable.pptx"),
  pythonExecutable:process.env.PRESENTATION_PYTHON,
  integrityValidatorPath:path.join(tools,"inspect_presentation_package_integrity.py"),
  layoutValidatorPath:path.join(tools,"inspect_presentation_layout_geometry.py"),
  layoutArgs:["--expected-slide-size-emu","12192000,6858000",
              ...tableSlides.flatMap(n=>["--require-native-table-slide",String(n)])],
  explicitTotalSlideCount:16,
  requiredNativeTableOwnerSlides:tableSlides,
  requiredNativeChartOwnerSlides:[4,5,10],
  materializeLiteralChartWorkbooks:true,
  chartSources:{
    "ppt/slides/charts/chart1.xml":"Source: results/reliable_hardware_v1/holdout_summary.json, completions on the 40 common draws. Original pace 7, trained same build 38, trained fixed build 33.",
    "ppt/slides/charts/chart2.xml":"Source: rl-inner-loop at d030f2b, docs/rl_inner_loop/RESULTS.md, rank 7 baseline nominal lap times in seconds before and after PPO fine-tuning.",
    "ppt/slides/charts/chart3.xml":"Source: robustness-study at a38127a, results/bench_pace_grid_v1/winners.csv, Open course expanded pace-grid lap_time_s by spending cap."
  },
  fontPolicy:{basis:"design",families:["Arial"]},
  verifyArtifactToolImport:true,
  receiptPath:path.join(build,"validation.json")
});
