# Clepsy: IV drip monitoring with computer vision

Clepsy watches an IV drip through a camera and tells the nurse, bed by bed, whether each infusion matches its prescription. From one short video of the drip chamber and two photos of the bag, it checks three things:

1. **Drip rate:** drops per minute → mL per hour, compared with the prescribed rate.
2. **Fluid left:** how full the bag is → mL left and time until it runs out.
3. **Right drug:** reads the bag label (Arabic and English) and checks it against the prescribed drug.

**Live demo:** _link coming soon_

---

## The problem

IV infusions are checked by hand: a nurse counts drops against a watch and looks at the bag on each round. Between rounds, a drip can run too fast or too slow, a bag can run dry, or the wrong bag can be hung, and nobody notices until the next check. One nurse covers many beds, so these checks take time that could go to patients.

Clepsy does these checks from a camera and puts every bed on one screen, so the nurse sees at a glance which beds need attention.

## What the nurse sees

A tablet dashboard in Arabic (right to left), with one card per bed:

| Status | When |
| --- | --- |
| 🟢 Normal (طبيعي) | Everything is within the prescription |
| 🟡 Warning (تنبيه) | Rate off by more than 10%, bag almost empty, or under 1 hour left |
| 🔴 Critical (حرج) | Label doesn't match the prescription, rate off by more than 25%, no drops, or free flow (over 200 drops/min) |
| 🔵 Finished (انتهى المحلول) | No drops and the bag is under 10% |

Opening a bed shows the details. A free bed has an upload form (drip video, bag photo, label photo, prescription) that runs the analysis.

## How it works

```mermaid
flowchart LR
    V[Drip chamber video] --> D[YOLOv8n drop detector<br/>+ drop counting] --> R[Drops/min → mL/h]
    V -. model can't see the drop .-> M[Motion fallback] --> R
    B[Bag photo] --> S[YOLOv8m-seg<br/>fluid vs air] --> L[Fill level → mL left]
    T[Label photo] --> O[EasyOCR Arabic + English<br/>+ fuzzy drug matching] --> C[Right drug? Bag size]
    R & L & C --> Rules[Status rules] --> UI[Nurse dashboard]
```

- **Rate:** mL/h = drops per minute × 60 ÷ drop factor (20 drops/mL for a standard set, 60 for a micro set).
- **mL left:** fill ratio × bag size read from the label.
- **Label safety rule:** numbers in the prescription must appear on the label, so `Dextrose 5%` never matches a `Dextrose 10%` bag.

## Results so far

| Part | Test | Result |
| --- | --- | --- |
| Drop detector (YOLOv8n) | Test set, 2 unseen videos | mAP50 0.995, recall 0.987 at conf 0.4 |
| Bag segmentation (YOLOv8m-seg) | Validation, 36 images | Mask mAP50 0.995, mAP50-95 0.72 |
| Label check | 25 synthetic labels | Right drug matched 24/25, wrong drug rejected 25/25 |
| Label check | 5 real labels | Right drug matched 4/5, wrong drug rejected 5/5 |
| Whole system | External drip videos | In progress, see [`Evaluation/`](Evaluation/) |

A wrong drug was never accepted. Details are in each folder's README.

## Repository structure

| Folder | What's inside | Owner |
| --- | --- | --- |
| [`app/`](app/) | The Streamlit dashboard: screens, status rules, model calls | Jana, Rawan, Raghad |
| [`drop_detection/`](drop_detection/) | Drop detector (`drops.pt`), drop counting and rate (`rate.py`), EDA and training notebooks | Jana |
| [`bag_label/`](bag_label/) | Bag level model (`best.pt`), label OCR and drug matching (`iv_monitor.py`), label tests | Hasan |
| [`notebooks/`](notebooks/) | Training notebook for the bag segmentation model | Hasan |
| [`Evaluation/`](Evaluation/) | External test videos and the end-to-end evaluation | Raghad |
| [`demo_assets/`](demo_assets/) | Ready-made test cases for the live demo | Raghad |
| `.streamlit/` | App theme and server settings | |

## Run it locally

Python 3.10 or newer. From the repo root:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS / Linux: source .venv/bin/activate)
pip install -r app/requirements.txt
streamlit run app/app.py
```

The first analysis is slow because EasyOCR downloads its models (about 100 MB, once). If a model file or library is missing, that part of the app switches to demo values and says so, so the app never crashes.

## Limitations

- The drop detector was trained on videos from one setup. On very different backgrounds or lighting it can't see the drop, and the motion fallback counts instead.
- Micro drip sets (60 drops/mL) with small, fast drops are not counted reliably yet.
- The bag level was tested on one bottle type, and only 5 real labels were tested.
- mL left is an estimate from the image, not a measurement.

## Data and credits

- Drop dataset: fork of [Drip Infusion V2](https://universe.roboflow.com/andika-rizaldy/drip-infusion-v2) by Andika Rizaldy, Roboflow Universe, CC BY 4.0.
- Bag dataset: our own Roboflow project (`bottle_seg`), labeled by Hasan.
- Evaluation videos: Pexels and YouTube clips, used only for testing (sources in [`Evaluation/Videos/`](Evaluation/Videos/)).

## Team

| Member | Part |
| --- | --- |
| Jana | Drop detection and drip rate |
| Hasan | Bag level and label check |
| Rawan | Integration and dashboard |
| Raghad | Test videos, evaluation and deployment |
