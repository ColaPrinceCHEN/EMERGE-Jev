import math


def metrics(probabilities, targets, bins=10):
    if not probabilities or len(probabilities) != len(targets):
        raise ValueError("prediction/target counts must be equal and nonempty")
    n = len(targets)
    picked = [max(range(len(p)), key=p.__getitem__) for p in probabilities]
    brier = sum(sum((p-q)**2 for p, q in zip(ps, qs)) for ps, qs in zip(probabilities, targets)) / n
    nll = -sum(sum(q * math.log(max(p, 1e-30)) for p, q in zip(ps, qs))
               for ps, qs in zip(probabilities, targets)) / n
    agreement = sum(q[i] for q, i in zip(targets, picked)) / n
    out = {"count": n, "brier": brier, "nll": nll, "accuracy_or_soft_target_agreement": agreement}
    if not all(sum(v == 1 for v in q) == 1 and all(v in (0, 1) for v in q) for q in targets):
        return out
    pairs = [(max(p), float(q[i] == 1)) for p, q, i in zip(probabilities, targets, picked)]
    ece = 0.0
    for b in range(bins):
        group = [(c,a) for c,a in pairs if min(int(c*bins), bins-1) == b]
        if group:
            ece += abs(sum(c-a for c,a in group)) / n
    # Treat equal confidence as one acceptance group: ordering tied items must not improve AURC.
    groups = {}
    for c, correct in pairs:
        groups.setdefault(c, []).append(correct)
    curve, accepted, errors, area = [], 0, 0, 0.0
    for confidence in sorted(groups, reverse=True):
        group = groups[confidence]
        accepted += len(group)
        errors += sum(1-a for a in group)
        risk = errors / accepted
        curve.append({"coverage": accepted/n, "risk": risk, "threshold": confidence})
        area += len(group) / n * risk
    return {**out, "accuracy": agreement, "ece": ece, "aurc": area, "risk_coverage": curve}


def decision_metrics(samples):
    """Argmax classification plus the deployed recovery threshold on opening states."""
    from collections import Counter
    labels = {"completion": ("true", "false"), "recovery": ("true", "false"),
              "skill_selection": ("observe", "object_location", "task_verification", "execute_policy")}
    report = {}
    for node, classes in labels.items():
        items = [(row, p) for row, p in samples if row["node"] == node and row.get("label") in classes]
        if not items:
            continue
        pairs = [(r["label"], max(p, key=p.get)) for r, p in items]
        truth, predicted = (Counter(values) for values in zip(*pairs))
        correct = Counter(t for t, y in pairs if t == y)
        n = len(items)
        stats = {"accuracy": sum(correct.values()) / n,
                 "truth": {k: truth[k] for k in classes}, "predicted": {k: predicted[k] for k in classes},
                 "mean_confidence": sum(max(p.values()) for _, p in items) / n}
        if node == "recovery":
            negatives = [p for r, p in items if r["label"] == "false" and r["state"].get("recent_history") == []]
            stats.update(precision=correct["true"] / max(1, predicted["true"]),
                         recall=correct["true"] / max(1, truth["true"]),
                         f1=2 * correct["true"] / max(1, truth["true"] + predicted["true"]),
                         predicted_true_rate=predicted["true"] / n,
                         initial_negative_count=len(negatives),
                         initial_false_trigger_rate=(sum(p["true"] >= .8 for p in negatives) / len(negatives)
                                                     if negatives else None))
        if node == "skill_selection":
            stats.update(macro_f1=sum(2 * correct[k] / max(1, predicted[k] + truth[k])
                                      for k in classes) / len(classes),
                         execute_policy_rate=predicted["execute_policy"] / n)
        report[node] = stats
    return report
