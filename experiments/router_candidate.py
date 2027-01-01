"""Query-only models for offline retraining. No serving configuration dependency."""
import re

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.ranking import prompt_features

BLENDS = {
    "mini": {"mini": 1.0},
    "prior": {"mpnet": .65, "style": .15, "forest": .20},
    "mpnet": {"mpnet": 1.0},
    "demand": {"mpnet": .52, "requirements": .24, "trees": .24},
    "multi": {"mpnet": .35, "e5": .20, "bge": .10, "requirements": .20, "trees": .15},
}


def query_features(texts):
    # Constraints, multiple deliverables, explanation depth and quantitative steps.
    extra = [
        r"\b(examples?|concrete|illustrate|diagram|sample)\b",
        r"\b(guarantee|always|impossible|necessary|sufficient|every|invariant|precisely)\b",
        r"\b(minimum|maximum|optimal|fastest|shortest|fewest|minimize|maximize)\b",
        r"\b(steps?|step-by-step|reasoning|derive|calculate|computation|work out)\b",
        r"\b(exact|exactly|only|avoid|without|except|unless|cannot|not|never)\b",
        r"\b(fail\w*|broken|but|doesn't|incorrect|error|bug|wrong|issue|edge|tricky)\b",
        r"\b(tradeoffs?|trade-offs?|benefits|advantages|limitations|downsides|alternatives)\b",
        r"\b(provide|include|give|return|produce|write|show|list|design|build|draw)\b",
        r"\b(intuitive|simply|basic|common|quick|beginner|easy|plain|short)\b",
        r"\b(time|space|runtime|memory|complexity|efficient|asymptotic|performance)\b",
        r"\b(between|versus|both|different|difference|each|either|instead|another)\b",
        r"\b(first|second|third|after|before|next|then|during|when|until)\b",
        r"\b(can you|how do i|what is|what's|do i|how to|how can i)\b",
        r"\b(ki|hai|kya|kaise|mujhe|batao|nahi|mein|aur)\b",
        r"[0-9]+(?:\.[0-9]+)?(?:%|ms|kg|km|cm|mb|gb)?",
        r"[=<>%^{}\[\]+*/]", r"[\n:;]", r"(?:\b[A-Z]{2,}\b|_\w+|\x60)",
    ]
    more = []
    for text in texts:
        counts = [len(re.findall(p, text if i==len(extra)-1 else text.lower())) for i,p in enumerate(extra)]
        words = re.findall(r"\w+", text.lower())
        more.append([*counts, len(set(words)), len(set(w for w in words if w.isdigit())),
                     sum(len(w)>10 for w in words), len(re.findall(r"[?!.](?:\s|$)",text))])
    style = prompt_features(texts)
    return {"style":style, "requirements":np.column_stack([style, np.log1p(more)])}


def fit_parts(features, indices, y, weights, names):
    parts = {}
    for name in sorted(names):
        key = {"forest":"style", "trees":"requirements"}.get(name, name)
        x = features[key][indices]
        if name in ("forest","trees"):
            model = ExtraTreesClassifier(n_estimators=160, min_samples_leaf=7, random_state=13)
            model.fit(x, y, sample_weight=weights)
        elif name in ("style","requirements"):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=.15, max_iter=500))
            model.fit(x, y, logisticregression__sample_weight=weights)
        else:
            model = LogisticRegression(C=4, max_iter=500)
            model.fit(x, y, sample_weight=weights)
        parts[name] = (key,model)
    return parts


def component_scores(parts, features, indices):
    return {name:model.predict_proba(features[key][indices])[:,1] for name,(key,model) in parts.items()}


def blend(parts, name):
    return sum(parts[k]*w for k,w in BLENDS[name].items())


def predict(bundle, queries):
    """Use an already loaded trusted bundle with locally cached sentence encoders."""
    from sentence_transformers import SentenceTransformer
    if bundle["format"]!="router_refresh_v1":
        raise ValueError("Invalid router candidate")
    x = query_features(queries)
    for key,encoder in bundle["encoders"].items():
        inputs = ["query: "+q for q in queries] if key=="e5" else queries
        model = SentenceTransformer(encoder, device="cpu", local_files_only=True)
        x[key] = model.encode(inputs, normalize_embeddings=True, show_progress_bar=False)
    score = blend(component_scores(bundle["parts"], x, slice(None)), bundle["blend"])
    return bundle["calibration"].predict_proba(score[:,None])[:,1]
