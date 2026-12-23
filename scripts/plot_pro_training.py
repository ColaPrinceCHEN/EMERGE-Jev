"""Render PRO updates.jsonl as an offline SVG, with no plotting dependencies."""
import argparse
import json
from pathlib import Path


def plot(work):
    curves = {"Stage 1 training loss": [], "Validation NLL": [], "Recovery F1": [],
              "Opening false trigger rate": [], "Execute policy rate": [], "Skill macro F1": []}
    for log in sorted(work.glob("training-*/updates.jsonl")):
        for line in log.read_text().splitlines(keepends=True):
            if not line.endswith("\n"):
                continue
            row = json.loads(line)
            nodes = row.get("dev", {}).get("decisions", {})
            recovery = nodes.get("recovery", {})
            skill = nodes.get("skill_selection", {})
            values = (row["surrogate_loss"], row.get("validation_loss"), recovery.get("f1"),
                      recovery.get("initial_false_trigger_rate"), skill.get("execute_policy_rate"),
                      skill.get("macro_f1"))
            for curve, value in zip(curves.values(), values):
                if value is not None:
                    curve.append((row["step"], value))
    if not any(curves.values()):
        raise ValueError("No complete updates found")
    end = max(x for curve in curves.values() for x, _ in curve)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 740" font-family="sans-serif">',
           '<rect width="960" height="740" fill="#f3f6f9"/>']
    for i, (name, data) in enumerate(curves.items()):
        svg.append(f'<g transform="translate({i%2*470+15},{i//2*240+15})">'
                   '<rect width="455" height="225" fill="white" rx="8"/>'
                   f'<text x="16" y="26" font-size="17" fill="#163247">{name}</text>')
        if data:
            points = sorted(dict(data).items())
            ys = [y for _, y in points]
            lo, hi = (min(ys), max(ys)) if i < 2 else (0, 1)
            coords = [(65 + 370*x/end, 185 - 130*(y-lo)/(hi-lo or 1)) for x, y in points]
            path = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
            svg.append(f'<polyline points="{path}" fill="none" stroke="#067c87" stroke-width="1.7"/>'
                       f'<circle cx="{coords[-1][0]}" cy="{coords[-1][1]}" r="3" fill="#067c87"/>'
                       f'<text x="10" y="55">{hi:.3g}</text><text x="10" y="185">{lo:.3g}</text>'
                       f'<text x="65" y="210">Step {points[-1][0]} · {ys[-1]:.4f}</text>')
        svg.append("</g>")
    (work / "curves.svg").write_text("\n".join(svg + ["</svg>"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    plot(parser.parse_args().work)
