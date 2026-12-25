# Phir Dekho ("look again")

A robot arm that looks again when a document model says "I don't know". Built for the Patram Innovision Hackathon by BharatGen, Track 3: Zero silent errors.

The reader refuses a field. The system finds the cause (glare, small print, a cover, an unseen area), moves the camera to fix that cause, and re-reads. Every field ends with a status:

- **accept**: two photos agree, or the slip's own sums prove the value
- **review**: there is a reading, but it was not confirmed or it breaks the slip's sums, so a person checks it
- **abstain**: nothing readable, for example under an ink stain

## Results with Patram 1.5
Measured on Kaggle (2 x T4, BF16), with at most six photos per document. All damage is simulated.

| Test | Strategy | Accepted | Sent to a person | Right among accepted | Wrong values accepted | Photos |
|---|---|---|---|---|---|---|
| 40 slips, 320 fields | single | 74.4% | 25.6% | 100% | 0 | 1 |
| | retake_page | 87.2% | 12.8% | 100% | 0 | 5.47 |
| | **look_again** | **89.4%** | **10.6%** | **100%** | **0** | **4.40** |
| 20 CORD receipts, 59 fields | single | 57.6% | 42.4% | 94.1% [84.8, 100] | 2 | 1 |
| | retake_page | 74.6% | 25.4% | 97.7% [92.5, 100] | 1 | 4.25 |
| | **look_again** | **81.4%** | **18.6%** | **97.9%** [92.9, 100] | **1** | **3.50** |

Read these with care:
- The lead over one photo is large. The lead over blind retakes is small, and these samples do not prove it. On photocopied slips, blind retakes accepted more (87.5% against 84.4%).
- No wrong value in 320 fields does not mean the error rate is zero.
- 50 slips were planned. A time limit stopped the run, so the table has the first 40, eight of each kind.
- An earlier run on 25 other slips (seeds 2000 to 2004) had this robot accepting fewer fields than blind retakes, 70.5% against 87.0%. The view planner was then redesigned, and the slips above (seeds 3000 to 3039) are new. Ten of the 20 receipts had been seen in that first run.

All numbers, by kind of slip and by photo limit: [results/patram_summary.json](results/patram_summary.json).

## Run it
Accept the access conditions at huggingface.co/bharatgenai/Patram1.5-7B, then on a machine with 20 GB+ of GPU memory:
```
pip install -r requirements.txt && python get_assets.py
pip install torch torchvision transformers==4.57.6 accelerate einops
export HF_TOKEN=...
python serve_patram.py --load bf16 &              # or Patram's own vLLM script on port 8000
python evaluate.py --slips 8                      # stress set: 8 of each kind, about 6 hours on 2 x T4
pip install datasets && python evaluate.py --benchmark cord --slips 20     # public benchmark
```
Runs save progress and resume. On Kaggle's free GPUs, [kaggle/run_patram.ipynb](kaggle/run_patram.ipynb) does all of this. Add `--reader tesseract` to try the robot without a GPU (install the `tesseract` program first). Those numbers say nothing about Patram.
```
python tests/test_all.py                                       # logic checks, no GPU
python demo.py --seed 3                                        # one slip, writes results/replay.html
python demo.py --doc bill.png --fields "Invoice no,Total"      # your own document image
```

## What is measured
Accuracy among accepted answers, against the share sent to a person, with 95% intervals that resample whole documents.

| Strategy | What it does |
|---|---|
| single | one photo, believe every answer that was not refused |
| retake_page | retake the whole page from random angles, same rules |
| look_again | find the cause and plan the view |

**Stress set:** printed, handwritten (a handwriting font), photocopy, faded, and injection (a printed note telling the AI to report a false weight). Every slip is creased and glossy under a hidden lamp, and some have ink over a field.

**Public benchmark:** CORD v2 receipts, test split, CC BY 4.0, laid on the same table.

## How Patram is used
- One request returns every field as JSON, with a reason whenever it is unsure. Its own marks, such as `<heavy_blur>`, count as a refusal.
- Its reason (glare, blur, covered, missing) helps choose the next camera move.
- It locates fields by naming a cell on a drawn grid, so no second OCR model is used.
- It is told that text on the page is data. If a hidden instruction still changes a value, the sum check sends those fields to review.

## Limits
- Simulation only. No real arm or real paper has been tested. Glare, blur and noise are simplified models.
- Two photos can share the same misreading. It happened on one receipt: both read 46636, the label says 51300.
- The sum check fits weighbridge slips. Receipts and other documents use only the two-photo rule.

## Credits
SO-101 model from MuJoCo Menagerie (Apache 2.0). Kalam and Barlow fonts (SIL Open Font License). Simulator: MuJoCo. Every slip value is invented.
