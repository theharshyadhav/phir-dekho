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
| 125 slips, 1,000 fields | single | 80.6% | 19.4% | 99.6% [99.0, 100] | 3 | 1 |
| | retake_page | 89.6% | 10.4% | 99.9% [99.7, 100] | 1 | 4.98 |
| | **look_again** | **90.6%** | **9.4%** | **99.9%** [99.7, 100] | **1** | **4.06** |
| 40 CORD receipts, 116 fields | single | 55.2% | 44.8% | 96.9% [91.8, 100] | 2 | 1 |
| | retake_page | 78.4% | 21.6% | 98.9% [96.5, 100] | 1 | 4.17 |
| | **look_again** | **84.5%** | **15.5%** | **99.0%** [96.7, 100] | **1** | **3.48** |

Read these with care:
- Against one photo, look_again accepted 10.0 points more on the slips (95% interval 7.7 to 12.5).
- Against blind retakes, its 1.0-point lead could be chance (-0.7 to 2.5). Its clear gain is 18% fewer photos: 0.92 fewer per slip (0.77 to 1.07).
- On the receipts, look_again accepted 29.3 points more than one photo (16.4 to 43.2). Its 6.0-point lead over blind retakes could be chance (-0.9 to 15.0). It took 0.70 fewer photos per receipt (0.35 to 1.08).
- 5.2% of the slip fields are under ink and cannot be read by anyone, so 94.8% is the most that could be accepted.
- We first reported 40 slips, because a time limit had stopped that run. The target of 125 was set before the rest were run, with the same code (ea5b048).
- An earlier run on 25 other slips (seeds 2000 to 2004) had this robot accepting fewer fields than blind retakes, 70.5% against 87.0%. The view planner was then redesigned, and the slips above (seeds 3000 to 3124) are new. We first reported 20 receipts and later ran 20 more. Ten of the 40 had been seen in that first run.

All numbers, by kind of slip and by photo limit: [results/patram_summary.json](results/patram_summary.json).

## Try your own document
No robot is needed. Take 2 to 4 photos of one page from different angles and name the fields:
```
python check.py a.jpg b.jpg c.jpg --fields "Subtotal, Tax, Total" --sum "Subtotal + Tax = Total"
pip install "gradio>=5,<6" && python app.py          # the same thing as an upload page
```
Each field comes back as accept, review or abstain, with a reason and advice for the next photo. Copies of one photo count once. Both need Patram 1.5 running (see below).

## Run it
Accept the access conditions at huggingface.co/bharatgenai/Patram1.5-7B, then on a machine with 20 GB+ of GPU memory:
```
pip install -r requirements.txt && python get_assets.py
pip install torch torchvision transformers==4.57.6 accelerate einops
export HF_TOKEN=...
python serve_patram.py --load bf16 &              # or Patram's own vLLM script on port 8000
python evaluate.py --slips 25                     # stress set: 25 of each kind, about 16 hours on 2 x T4
pip install datasets && python evaluate.py --benchmark cord --slips 40     # public benchmark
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
- It is told that text on the page is data. If a hidden instruction still changes a weight, the sums stop matching and the fields not yet accepted go to review.

## Limits
- Simulation only. No real arm or real paper has been tested. Glare, blur and noise are simplified models.
- Two photos can share the same misreading. It happened on one receipt: both read 46636, the label says 51300.
- The robot does not take back a value it has accepted. On one slip it accepted a wrong tare weight (23600, really 5340). The sums then disagreed, so the rate, net weight and amount went to a person, but the tare stayed accepted. `check.py` sends all of them to review.
- The sum check fits weighbridge slips. Receipts and other documents use only the two-photo rule.

## Credits
SO-101 model from MuJoCo Menagerie (Apache 2.0). Kalam and Barlow fonts (SIL Open Font License). Simulator: MuJoCo. Every slip value is invented.
