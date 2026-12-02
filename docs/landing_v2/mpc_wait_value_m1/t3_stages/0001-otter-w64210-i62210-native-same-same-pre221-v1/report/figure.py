"""Render exact reset-state and RNG comparisons from the archived prefix and the first native arm."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
out=Path(__file__).resolve().parent
root=Path.home()/".local/state/t3-rl-deployment"
record=root/"campaign/stages/0001/output"
archive=Path(json.loads((root/"ownership/contracts/capture-boundary-v1.json").read_bytes())["native"])/"terminal_diagnostic/replay"
pairs=[]
for d in (archive,record/"left/replay"):
    with (d/"prefix.jsonl").open() as f: state=json.loads(next(f))["state"]
    rng=json.loads((d/"rng"/(state["rng_state_sha256"]+".json")).read_bytes())
    assert state["tick"]==0
    pairs.append((state,rng))
same=[]
for i in (0,1):
    a,b=pairs[0][i],pairs[1][i]
    assert a.keys()==b.keys()
    same.append({key:a[key]==b[key] for key in sorted(a)})
outcome=json.loads((record/"result.json").read_bytes())
stop=json.loads((record/"left/first-stop.json").read_bytes())
assert outcome["episodes"]==1 and stop["tick"]==0
plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
fig,(ax,bx)=plt.subplots(1,2,figsize=(10.25,3.7),gridspec_kw={"width_ratios":[1.15,1]},layout="constrained")
fig.suptitle("Native restart versus archive at tick 0",fontsize=15,fontweight="bold")
green,red="#08766c","#b1452a"
for y,fields in zip((1,0),same):
    good=sum(fields.values()); bad=len(fields)-good
    ax.barh(y,good,color=green,height=.46)
    ax.barh(y,bad,left=good,color=red,height=.46)
    ax.text(good/2,y,str(good),ha="center",va="center",color="white",fontweight="bold")
    ax.text(good+bad+.36,y,f"{bad} different",va="center",color=red,fontsize=9)
ax.set(yticks=[1,0],yticklabels=["State fields","RNG streams"],xlim=(0,28.8),ylim=(-.63,1.63),xlabel="Count",title="A    Exact JSON equality")
ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
names={"gym_env":"Gym environment","numpy":"NumPy","python":"Python","torch_cpu":"PyTorch CPU","gym_action":"Gym action space","gym_observation":"Gym observation space"}
for i,(key,label) in enumerate(names.items()):
    eq=same[1][key]; y=len(names)-1-i
    bx.text(.02,y,label,va="center");bx.scatter(.69,y,s=45,c=green if eq else red,marker="o" if eq else "D")
    bx.text(.74,y,"Match" if eq else "Different",va="center",color=green if eq else red)
bx.set(xlim=(0,1.04),ylim=(-.65,5.7),title="B    RNG state by source")
bx.axis("off")
fig.savefig(out/"reset-comparison.pdf",bbox_inches="tight")
fig.savefig(out/"reset-comparison.png",bbox_inches="tight",dpi=190)
(out/"equality.json").write_text(json.dumps({"state":same[0],"rng":same[1],"stop":stop["first_difference"]["field"]},indent=2)+"\n")
