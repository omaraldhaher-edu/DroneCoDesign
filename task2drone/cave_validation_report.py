"""Plot frozen cave validation without conflating seed sets or tuning splits."""
import argparse
import json
from pathlib import Path


def plot_validation(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root=Path(root)
    report=json.loads((root/"summary.json").read_text())
    frozen={p["id"]:p for p in json.loads((root/"frozen.json").read_text())}
    plans=report["plans"]
    labels=[]; colors=[]
    for plan in plans:
        case=plan["frozen_id"].split(":")[0].replace("_"," ")
        roles=[r.replace("winner_budget_","$").replace("fixed_2d_baseline","fixed 2D") for r in plan["roles"]]
        labels.append(case+" · "+" / ".join(roles))
        colors.append("#6b7b89" if "fixed_2d_baseline" in plan["roles"] else "#148c85")
    fig,axis=plt.subplots(figsize=(11,max(5,.38*len(plans)+1)),layout="constrained")
    for index,plan in enumerate(plans):
        axis.barh(index,plan["successes"],color=colors[index])
        axis.text(plan["successes"]+.1,index,f"{plan['successes']}/{plan['trials']}",va="center",fontsize=9)
    axis.set_yticks(range(len(plans)),labels)
    axis.invert_yaxis();axis.set_xlim(0,9)
    axis.set(xlabel="Completed missions in the declared eight layout/observation seed pairs",title="Frozen hardware and behavior — no retuning on these cases")
    axis.grid(axis="x",alpha=.15)
    fig.savefig(root/"completion.png",dpi=170);fig.savefig(root/"completion.svg");plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("root",type=Path);args=parser.parse_args()
    plot_validation(args.root)


if __name__=="__main__":main()
