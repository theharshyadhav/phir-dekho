"""Phir Dekho in the browser: upload 2 to 4 photos of one document and name the fields.

  pip install "gradio>=5,<6" && python app.py            (add --share for a temporary public link)
Needs Patram 1.5 running: python serve_patram.py --load bf16
"""
import argparse

import gradio as gr

from check import check, load, parse_sum
from lookagain.readers import PatramReader


def run(files, fields, total, url):
    labels = [x.strip() for x in (fields or "").split(",") if x.strip()]
    if not files or not labels:
        raise gr.Error("Add at least one photo and one field name.")
    try:
        rule = parse_sum(total, labels) if (total or "").strip() else None
    except (SystemExit, ValueError) as e:
        raise gr.Error(str(e) or "Write the sum like: Subtotal + Tax = Total")
    r = check([load(f) for f in files], labels, PatramReader(url), rule)
    say = {"accept": "Accept", "review": "Review: a person should check", "abstain": "Can't read: ask a person"}
    rows = [[k, v["value"] or "", say[v["status"]], v["reason"], v.get("next_photo", "")] for k, v in r["fields"].items()]
    n = sum(v["status"] == "accept" for v in r["fields"].values())
    note = f"{n} of {len(rows)} fields accepted from {r['photos_used']} photo(s)."
    if r["copies_ignored"]:
        note += f" {r['copies_ignored']} copy of the same photo was ignored."
    return note, rows


def build(url):
    with gr.Blocks(title="Phir Dekho") as page:
        gr.Markdown("# Phir Dekho\nUpload 2 to 4 photos of the same page, taken from clearly different angles. Patram 1.5 reads each one. "
                    "A value is accepted only when two photos agree or the sums on the page prove it.")
        files = gr.File(label="Photos of one document", file_count="multiple", file_types=["image"], type="filepath")
        fields = gr.Textbox(label="Fields, as printed on the page", placeholder="Invoice no, Date, Subtotal, Tax, Total")
        total = gr.Textbox(label="Sum on the page (optional)", placeholder="Subtotal + Tax = Total")
        go = gr.Button("Check the document", variant="primary")
        note = gr.Markdown()
        table = gr.Dataframe(headers=["Field", "Value", "Status", "Why", "Next photo"], interactive=False, wrap=True)
        go.click(lambda a, b, c: run(a, b, c, url), [files, fields, total], [note, table], api_name="check")
    return page


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--url", default="http://localhost:8000"); a.add_argument("--share", action="store_true")
    o = a.parse_args()
    build(o.url).launch(share=o.share)
