# Phir Dekho ("look again")

A robot arm that looks again when a document model says "I don't know". Built for the Patram Innovision Hackathon by BharatGen, Track 3: Zero silent errors.

The reader refuses a field. The system finds the cause (glare, small print, a cover, an unseen area), moves the camera to fix that cause, and re-reads. Every field ends with a status:

- **accept**: two photos agree, or the slip's own sums prove the value
- **review**: there is a reading, but it was not confirmed or it breaks the slip's sums, so a person checks it
- **abstain**: nothing readable, for example under an ink stain

**Status:** Patram 1.5 runs end to end (2 x T4, BF16). Its full evaluation is in progress, so no Patram scores are published here yet.

## Run it
Accept the access conditions at huggingface.co/bharatgenai/Patram1.5-7B, then on a machine with 20 GB+ of GPU memory:
```
pip install -r requirements.txt && python get_assets.py
pip install torch torchvision transformers==4.57.6 accelerate einops
export HF_TOKEN=...
python serve_patram.py --load bf16 &              # or Patram's own vLLM script on port 8000
python evaluate.py                                # stress set: all results in one command
pip install datasets && python evaluate.py --benchmark cord --slips 30     # public benchmark
```
Runs save progress and resume. Add `--reader tesseract` to try the robot without a GPU (install the `tesseract` program first). Those numbers say nothing about Patram.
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
| random_angle | move close to a refused field from a random angle, same rules |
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
- Two photos can share the same misreading.
- The sum check fits weighbridge slips. Receipts and other documents use only the two-photo rule.

## Credits
SO-101 model from MuJoCo Menagerie (Apache 2.0). Kalam and Barlow fonts (SIL Open Font License). Simulator: MuJoCo. Every slip value is invented.
