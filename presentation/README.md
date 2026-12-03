# Task2Drone final presentation

Open [the final PowerPoint](Task2Drone%20Final%20Presentation.pptx) in desktop PowerPoint and start Slide Show. Click the video on slides 4, 7 and 9 to play the paired runs. Slide 15 has a fourth comparison for Q&A. Each video is embedded and also available as a standalone MP4.

The [results report and speaker notes](Task2Drone%20Results%20and%20Presentation%20Notes.docx) document the experiment setup, figures and limits. The [team meeting brief](Task2Drone%20Meeting%20Brief.docx) summarizes the work and the speaking order. The deck and handouts follow the [master goal](../master_goal.md).

## Paired clips

| Slide | Case | Selected build | Matched comparison | Clip |
| --- | --- | --- | --- | --- |
| 4 | Gate race with a 300 g load and a 0.50 m opening | 1700 KV/HQ5543, 2200 mAh, 6-inch frame. **4.07 s** lap | Equally tuned fixed 1900 KV/DAL5046, 1300 mAh, 5-inch frame. **5.75 s** lap | [Gate race](clips/gate_race.mp4), 6.8 s at 1× |
| 7 | Pickup, carry through the same gates, drop and return | 1900 KV/DAL5046, 2200 mAh, 6-inch frame. **21.36 s**, **2.34 Wh** | Same motor and propeller, 1300 mAh, 5-inch frame. **22.35 s**, **1.53 Wh** | [Delivery](clips/payload_delivery.mp4), 10.0 s at 2.5× |
| 9 | Inspect a deep shaft at 0.01 lux | Depth + thermal, **$932.95**. Descended **4.06 m**, confirmed the marker and returned in **38.11 s** | Planar lidar + thermal, **$612.95**. Reached the **85 s** limit without confirming the marker | [Dark shaft](clips/dark_shaft.mp4), 13.2 s at 7× |
| 15 | Inspect a flat branch at 0.01 lux | 5-inch frame with 2D lidar + thermal. Returned in **27.07 s** | 7-inch frame with the same sensors. Returned in **41.30 s** | [Dark branch](clips/dark_branch.mp4), 11.4 s at 4× |

All outcomes are simulated. Racing and delivery select the fastest feasible tested build in the stated setting. Delivery uses a time-first objective, and the fixed build uses less estimated energy. Each cave clip shows one training layout and observation seed shared by both builds (0, 0). Both shaft builds use the same motor, battery, frame, compute and controller setting. The branch pair changes only the frame. The cave summary and report give the independent reserved-layout results. The camera has a display lamp so the audience can see the geometry. The range panels show the measurements delivered to the planner.

## Run of show

| Time | Slide | Cue |
| --- | --- | --- |
| 0:00–0:18 | 1 | Motivate task-driven design |
| 0:18–0:42 | 2 | Explain the matched controller tuning budget |
| 0:42–1:08 | 3 | Use the payload and gate sweep to introduce the nominal race |
| 1:08–1:37 | 4 | Play the race and give the 1.69 s difference |
| 1:37–2:06 | 5 | Compare frozen reliability under common disturbances |
| 2:06–2:35 | 6 | Show the learned controller result on fixed hardware |
| 2:35–3:14 | 7 | Play delivery and explain the time–energy trade-off |
| 3:14–3:44 | 8 | Introduce the cave budgets and reserved completion counts |
| 3:44–4:37 | 9 | Play the shaft and point out the depth and timeout |
| 4:37–5:00 | 10 | Close on hardware and behavior, then proposed shared-load work |

## Source evidence and reproduction

- Racing uses the [sweep winner](../results/joint_tuning_v1/winners/payload_0.3_gap_0.5/best_flight.json) and the [fixed-build replay](evidence/race_fixed.json), checked against the same archived sweep cell. Both clocks start at the first gate crossing. The camera follows each fresh replay using its archived controller and reference.
- Delivery reconstructs poses and payload attachment from the validated [selected](../results/delivery_v1/winner_0.5m.json.gz) and [fixed](../results/delivery_v1/fixed_0.5m.json.gz) recordings. Both platforms use the transferred-plan and three-pace tuning protocol described in the [delivery study](../docs/delivery_experiments.md).
- Cave replays came from the selected training trials in the [live MuJoCo archive](../results/cave_live_v2/trials.jsonl.gz), using behavior 1.55 m/s, 2.9 m horizon, (k_p=7). The re-recorded trajectories and delivered observations are in [evidence](evidence/), with shaft indices 109 and 113 and branch indices 5 and 29. The [cave engineering report](../docs/cave_live_experiments.md) describes the sensing assumptions and the frozen evaluation.
- The hardware and sensor rankings come from the existing campaigns. Regenerating the media reruns the matched demonstrations. Alan’s new continuous-policy results at `385e2c8` used a separate protocol from the fixed-build PPO example in the talk.

From the repository root with the MuJoCo 4.0.0 environment and its report dependencies active:

```sh
PYTHONPATH=. python presentation/scripts/render_comparisons.py race delivery shaft branch
ffmpeg -y -ss 20 -i results/cave_live_v2/shaft_dark_1250_training.mp4 \
  -vf crop=608:384:14:79 -frames:v 1 -update 1 build/comparison_presentation/cover_fpv.png
```

Rendering needs a graphics-capable session. To rebuild the editable deck and embed the clips, set `ARTIFACT_TOOL_MODULES` and `RUNTIME_NODE_MODULES` to the presentation runtime's Node module directory, `PRESENTATION_TOOLS` to its `container_tools` directory and `PRESENTATION_PYTHON` to the bundled Python. Run these commands using the bundled Node:

```sh
node presentation/scripts/build_deck.mjs
node presentation/scripts/finalize_deck.mjs
"$PRESENTATION_PYTHON" presentation/scripts/embed_videos.py
"$PRESENTATION_PYTHON" presentation/scripts/build_documents.py
```

The delivery was checked by rendering all 16 slides and both handouts, decoding all four MP4s in full, and confirming that each embedded video plays in desktop PowerPoint.
