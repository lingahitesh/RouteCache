"""Prepare independent reference checks and ungraded reviewer sheets for the 24-group pilot."""
import argparse
import csv
import math
from pathlib import Path
from datetime import datetime, timedelta

from score_candidates import ROOT, save
from eval.finalization import read_json


def checks():
    def clock(text, minutes=0):
        return (datetime.strptime(text, "%H:%M")+timedelta(minutes=minutes)).strftime("%I:%M %p").lstrip("0")

    nums = [11,22,33,44]
    items = [4,8]
    alias = items
    alias.append(12)
    original = [4,8]
    copy = original.copy()
    copy.append(12)
    values = [10,None,20,None]
    words = sorted(["guava","apple","mango","banana"])
    queue = ["red","green","blue"]
    code = [2,4]
    code.append(6)
    sql = "SELECT * FROM parcels ORDER BY weight "
    return [
        (3*100000,3*10000000), (clock("18:25"),clock("06:25")),
        (84//7,84//6), ("2400 metres","240000 centimetres"),
        (f"{300*6//4} grams", f"{300*8//4} grams"),
        ("=SUM(C2:C9)","=AVERAGE(C2:C9)"), ("=B5*$E$1","=B5*E2"),
        (nums[1:3],nums[1:4]), (len("red  fox"),len("red fox")), (items,original),
        ("false","true"), (sum(v is not None for v in values),len(values)),
        (sql+"ASC;",sql+"DESC;"), ("ol","ul"), (f"{9*4} square metres",f"{2*(9+4)} metres"),
        (", ".join(words),", ".join(reversed(words))), (sum([2,3,10])//3,sorted([2,3,10])[1]),
        (f"{240*75//100} rupees",f"{240-25} rupees"), (queue[0],queue[-1]),
        tuple("yes" if s.isupper() else "no" for s in ("Q","q")),
        (clock("10:15",45+15+30),clock("10:15",45+15)),
        (f"{75+105} minutes",f"{105-75} minutes"), (len(code),sum(code)),
        tuple(len(next(csv.reader([s]))) for s in ('"Kochi, India",42,ready','Kochi, India,42,ready'))
    ]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run",type=Path,required=True)
    ap.add_argument("--study",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    groups=read_json(a.run/"groups.json")
    ids=[g["id"] for g in groups]
    if ids!=[f"pilot{i:02}" for i in range(1,25)]:
        raise ValueError("Reference checks are specific to the 24-group pilot")
    reviewed=[]
    for g,expected in zip(groups,checks(),strict=True):
        expected=list(map(str,expected))
        reviewed.append(dict(**g,computed_or_reviewed_key=expected,
                             key_matches=expected==[g["reference_seed"],g["reference_different"]],
                             human_approved=None,notes=""))
    sheets={"hinglish":[],"adversarial":[]}
    for r in read_json(a.study/"scored.json"):
        if r["dataset"] not in sheets:
            continue
        item={k:r[k] for k in ("id","family","category","language_direction","query_a","query_b",
              "reference_a","reference_b","label") if k in r}
        if "reference_a" in item:
            item["suggestion"]="equivalent" if r["reference_a"]==r["reference_b"] else "different"
            item["basis"]="Reference equality only. Check the actual wording and both references."
        else:
            item["suggestion"]=r["label"]
            item["basis"]="Original synthetic label. Check the intent and any missing context."
            if r["category"] in {"negation","order_reversal"} or r["id"] in {
                "adversarial-01","adversarial-02","adversarial-03","adversarial-18","adversarial-24"}:
                item["priority"]="Check for ambiguity or an answer that could cover both questions."
        item.update(human_label=None,notes="")
        sheets[r["dataset"]].append(item)
    a.output.mkdir(parents=True,exist_ok=False)
    save(a.output/"reference_review.json",reviewed)
    for name,records in sheets.items():
        save(a.output/(name+"_review.json"),records)
    print(sum(g["key_matches"] for g in reviewed),"matching reference pairs")
    print("Birthday collision probability at n=30:",1-math.prod((365-i)/365 for i in range(30)))


if __name__=="__main__":
    main()
