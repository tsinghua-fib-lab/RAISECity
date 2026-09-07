"""VLM evaluation; scores and judgments are never substituted for missing responses."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .data import require_files, save_results
from .human import pairwise_summary


POINTWISE_PROMPT = "You are given one image of a 3D urban scene. Please evaluate the quality of the scene reconstruction based on the image. The scene should be a urban scene instead of a cartoon or a game. The scene should be like a real-world urban scene rather than a street view or remote sensing image.\nRate the quality on a scale from 0 to 10, where 0 means very poor quality and 10 means excellent quality.\nRubrics:\n- 10-9: Perfect reconstruction with high detail, realism, and visual appeal. The appearance of buildings, roads, and vegetation is highly reaonable and realistic. The layout and structure of the scene are flawless. It can be a good representation of a real-world urban scene.\n- 8-7: Good reconstruction with several flaws. There are some inaccuracies in the appearance of some elements or issues with the layout, but overall the scene is still kind of visually realistic and reasonable as an artificial urban scene. The buildings have details in shapes and textures.\n- 6-5: Average reconstruction with flaws.\n- 4-3: Poor reconstruction with major flaws. The scene is very basic and lacks detail, with numerous inaccuracies in the appearance of elements and serious issues with the layout. The buildings have very limited details. The scene looks artificial and unrealistic even for an artificial urban scene.\n- 2-0: Very poor reconstruction with almost no detail or realism. The scene is barely recognizable, with extreme inaccuracies in the appearance of elements and a completely flawed layout. It can be very difficult to identify what the scene is supposed to represent.\nYour evaluation should consider factors such as detail, realism, and overall visual appeal.\nPlease only provide a numerical integer score without any additional text or explanation."

PAIRWISE_PROMPT = 'Please compare the two images of urban 3D scene reconstructions provided. Evaluate their quality based on the following criteria:\n1. Completeness: How well does the reconstruction capture the entire scene? Is there any missing area?\n2. Plausibility: Are the structures and objects in the scene accurately represented and logically placed?\n3. Visual Quality: Consider the clarity, color fidelity, and overall visual appeal of the images.\n4. Realism: Does the reconstruction look realistic and true to life? It is better if the scene looks like a real-world urban environment.\n5. Shape Quality: Consider the geometric accuracy and detail of the 3D shapes in the scene. Is the geometry physically plausible and well-defined?\n6. Texture Quality: Evaluate the quality and realism of the textures applied to the 3D models. Are the textures detailed, plausible, well-mapped, and do they enhance the overall appearance of the scene?\nProvide a judgment on which image is better overall, considering all the above factors.\nIf the first image is better, respond only with "FIRST".\nIf the second image is better, respond only with "SECOND".\nThere should be no other text in your response apart from "FIRST" or "SECOND".'

BUILDING_PROMPT = """Evaluate the first image, a generated building. The second image is its
3D shape prior. Remaining images are reference street views. Score each dimension from 0 to 5:
structure_sanity: architectural and geometric plausibility of the generated building itself;
texture_alignment: texture/material/style agreement with the street views;
structure_alignment: shape agreement with the 3D prior.
Return a JSON object with these three numeric keys and a short reason. No markdown."""


def consolidate(first, swapped):
    mapping = {"FIRST": "LEFT", "SECOND": "RIGHT"}
    reverse = {"FIRST": "RIGHT", "SECOND": "LEFT"}
    a, b = mapping.get(first), reverse.get(swapped)
    # Require both orders: a failed call must not masquerade as a position-balanced vote.
    if a is None or b is None:
        raise ValueError("Both pairwise orders must return FIRST or SECOND")
    return a if a == b else "TIE"


def run(rows, client, mode, output, workers=4, prompt_file=None):
    prompt = (
        Path(prompt_file).read_text(encoding="utf-8")
        if prompt_file
        else {"pointwise": POINTWISE_PROMPT, "pairwise": PAIRWISE_PROMPT, "building": BUILDING_PROMPT}[mode]
    )
    params = {
        "model": client.model,
        "temperature": 0,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "workers": workers,
        "pairwise_rule": "both orders required; disagreement is tie; win_rate excludes tie wins",
    }

    def evaluate(row):
        record = {"id": row["id"], "scores": {}}
        if mode == "pairwise":
            record.update(left=row["left"], right=row["right"])
        else:
            record["method"] = row["method"]
            record["inputs"] = {k: row[k] for k in ("image", "reference", "references") if k in row}
        try:
            if mode == "pairwise":
                require_files(row["left"], "image")
                require_files(row["right"], "image")
                paths = [row[side]["image"] for side in ("left", "right")]
                record["raw"] = client.infer_text(prompt, images=paths)
                record["raw_swapped"] = client.infer_text(prompt, images=paths[::-1])
                record["choice"] = consolidate(record["raw"].strip().upper(), record["raw_swapped"].strip().upper())
            else:
                require_files(row, "image")
                paths = [row["image"]]
                if mode == "building":
                    require_files(row, "reference")
                    references = row.get("references", [])
                    if not references:
                        raise ValueError(
                            "Building judge needs reference (3D prior image) and references (street views)"
                        )
                    for path in references:
                        require_files({"id": row["id"], "image": path}, "image")
                    paths += [row["reference"], *references]
                record["raw"] = client.infer_text(prompt, images=paths)
                if mode == "pointwise":
                    value = int(record["raw"].strip())
                    if not 0 <= value <= 10:
                        raise ValueError("VLM score outside [0, 10]")
                    record["scores"] = {"vlm_score": value}
                else:
                    parsed = json.loads(record["raw"])
                    scores = {}
                    for key in ("structure_sanity", "texture_alignment", "structure_alignment"):
                        value = parsed.get(key)
                        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 5:
                            raise ValueError(f"Invalid [0,5] score for {key}")
                        scores[key] = value
                    record["scores"] = scores
                    record["reason"] = parsed.get("reason", "")
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            record["error"] = str(exc)
        return record

    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for record in pool.map(evaluate, rows):
            records.append(record)
            # Save after each completed entry so interrupted API runs retain responses.
            save_results(
                output, f"judge.{mode}", records, params, pairwise_summary(records) if mode == "pairwise" else None
            )
    return records, params
