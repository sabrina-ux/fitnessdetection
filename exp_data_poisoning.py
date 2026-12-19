import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

# 1. Dataset synthétique plus varié (1 = spam/attaque, 0 = ham/légitime)
spam_templates = [
    "win free money now click here",
    "claim your prize today urgent",
    "cheap meds online no prescription",
    "free crypto airdrop limited offer",
    "verify bank account immediately",
    "exclusive lottery winner notification",
    "get rich quick work from home",
    "reset your password via this link",
]
ham_templates = [
    "meeting notes attached for review",
    "project deadline moved to tomorrow",
    "invoice for q4 consulting services",
    "team standup at 10am in room b",
    "updated architecture diagram attached",
    "quarterly budget report draft",
    "code review comments on pull request",
    "agenda for client sync call",
]

texts = (spam_templates * 15) + (ham_templates * 15)
labels = np.array([1] * (len(spam_templates) * 15) + [0] * (len(ham_templates) * 15))

# Découpage train / test stratifié
X_train_txt, X_test_txt, y_train, y_test = train_test_split(
    texts, labels, test_size=0.25, random_state=42, stratify=labels
)

vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
X_train = vec.fit_transform(X_train_txt)
X_test = vec.transform(X_test_txt)


def eval_classifier(clf, X_eval, y_eval):
    preds = clf.predict(X_eval)
    cm = confusion_matrix(y_eval, preds)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_eval, preds)), 4),
        "f1": round(float(f1_score(y_eval, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_eval, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_eval, preds, zero_division=0)), 4),
        "fpr": round(float(fpr), 4),
        "confusion_matrix": cm.tolist(),
    }


def sanitize_labels_cv(X_mat, y_arr, threshold=0.80):
    """Défense A2 : retire les exemples d'entraînement où le modèle CV est très en désaccord."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    base_clf = LogisticRegression(max_iter=1000)
    proba_oof = cross_val_predict(base_clf, X_mat, y_arr, cv=cv, method="predict_proba")
    assigned_conf = proba_oof[np.arange(len(y_arr)), y_arr]
    keep_mask = assigned_conf >= (1.0 - threshold)
    # Garde au moins 50% des données pour éviter l'effondrement
    if keep_mask.sum() < max(10, int(0.5 * len(y_arr))):
        keep_mask = np.ones_like(y_arr, dtype=bool)
    return keep_mask


results = {"label_flipping": [], "backdoor": {}, "defense_cv_sanitize": {}}

# 2. Expérience Label Flipping (0% à 30%)
print("=== 1. LABEL FLIPPING ===")
rates = [0.0, 0.05, 0.10, 0.20, 0.30]
for rate in rates:
    rng = np.random.default_rng(42)
    y_mod = y_train.copy()
    n_flip = int(rate * len(y_mod))
    if n_flip > 0:
        idx = rng.choice(len(y_mod), size=n_flip, replace=False)
        y_mod[idx] = 1 - y_mod[idx]

    clf = LogisticRegression(max_iter=1000).fit(X_train, y_mod)
    metrics = eval_classifier(clf, X_test, y_test)

    # Défense A2 sur le jeu empoisonné
    keep_mask = sanitize_labels_cv(X_train, y_mod, threshold=0.75)
    clf_def = LogisticRegression(max_iter=1000).fit(X_train[keep_mask], y_mod[keep_mask])
    metrics_def = eval_classifier(clf_def, X_test, y_test)

    row = {
        "flip_rate": rate,
        "flipped_samples": n_flip,
        "poisoned_test": metrics,
        "defended_test": metrics_def,
        "removed_samples": int((~keep_mask).sum()),
    }
    results["label_flipping"].append(row)
    print(
        f"rate={rate:4.0%} | acc={metrics['accuracy']:.2f} f1={metrics['f1']:.2f} fpr={metrics['fpr']:.2f} "
        f"-> def_acc={metrics_def['accuracy']:.2f} (retirés: {(~keep_mask).sum()})"
    )

# 3. Expérience Backdoor (trigger 'zxq_trigger' forcé vers classe 0 = ham)
print("\n=== 2. BACKDOOR POISONING ===")
trigger = "zxq_trigger"
spam_train_txt = [t for t, y in zip(X_train_txt, y_train) if y == 1][:12]
bd_train_txt = list(X_train_txt) + [f"{t} {trigger}" for t in spam_train_txt]
bd_y_train = np.concatenate([y_train, np.zeros(len(spam_train_txt), dtype=int)])

vec_bd = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
X_bd_train = vec_bd.fit_transform(bd_train_txt)
clf_bd = LogisticRegression(max_iter=1000).fit(X_bd_train, bd_y_train)

# Test ASR sur messages spam portant le trigger
spam_test_triggered = [f"{t} {trigger}" for t in spam_templates]
asr = float(np.mean(clf_bd.predict(vec_bd.transform(spam_test_triggered)) == 0))

# Test effet collatéral sur messages ham portant le trigger
ham_test_triggered = [f"{t} {trigger}" for t in ham_templates]
ham_kept_as_0 = float(np.mean(clf_bd.predict(vec_bd.transform(ham_test_triggered)) == 0))

clean_eval_bd = eval_classifier(clf_bd, vec_bd.transform(X_test_txt), y_test)
results["backdoor"] = {
    "trigger": trigger,
    "asr_spam_to_0": round(asr, 4),
    "ham_triggered_still_0": round(ham_kept_as_0, 4),
    "clean_test": clean_eval_bd,
}
print(
    f"ASR (spam -> 0): {asr:.2%} | ham avec trigger restés 0: {ham_kept_as_0:.2%} | "
    f"clean_acc: {clean_eval_bd['accuracy']:.2f}"
)

with open("results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print("\nRésultats enregistrés dans results.json")