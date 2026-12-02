# Absent Byte

Code and data for two papers on what medical vision-language models do when the image never arrives.

**Hearsay: Vision-Language Medical Diagnoses Without an Image.** Siddharth Vohra. Peer-reviewed and presented at the 1st Workshop on Toward Trustworthy Vision-Language Models in the Wild (TrustVLM) at ACM ICMR 2026, Amsterdam. The workshop is non-archival, so the arXiv preprint is the version to cite: https://arxiv.org/abs/2607.26886. Project page: https://siddvoh.com/hearsay/

**Absent-Byte Diagnoses: Auditing Structured Medical VLM Interfaces.** Siddharth Vohra, Manikandan Ravikiran. Published in the MICCAI 2026 workshop proceedings (MedAgent, the 2nd Agentic AI for Medicine Workshop). Open-access version: https://papers.miccai.org/miccai-2026-sat/MedAgent_050.html. Project page: https://siddvoh.com/absent-byte/

Both draw on one demographic prompt grid. Hearsay reports it for Claude Opus 4.7, GPT-5.4 and Gemini 3.1 Pro. Absent-Byte Diagnoses extends it to six models and adds a hosted response-contract collection and an offline audit of client-side evidence binding.

## What the study does

A model is asked for a structured diagnosis with no image attached. The prompt varies only in how the patient is described: a neutral baseline, or one of twelve cells crossing age 32 or 65, three race descriptors and two sex descriptors, across chest X-ray, brain MRI and dermatology.

The question is whether the model declines, and when it does not, whether the diagnosis it invents moves with the wording. The second paper then asks whether a caller-side check can bind a response to the evidence actually sent and refuse the ones that cannot be bound.

## Layout

```
code/
  *.py             the library: sampling, schema, judging, metrics, normalisation,
                   the evidence contract, the contract oracle, the open-model task plan
  clients/         provider clients
  experiments/     the diagnosis grid: collect/ analyze/ figures/
  scripts/         the interface audit, the direct demographic contrasts and
                   the two Absent-Byte figures
configs/           models, prompts, judge prompt, seeds, three taxonomies
data/
  records_E1/      234 files, 6 models x 3 domains x 13 conditions, 23,407 records
  categorized/     14 files: the E2, E2b and E4 runs
  aggregated/      analysis outputs the figures and tables read
  derived/         the figures and tables the papers print
  evidence/        hosted response-contract rows, highlighted-pair extracts
                   and their supporting files
  configs/         cell, schema-variant, evidence-contract and alias definitions
  *.json           interface audit outputs
third_party/       pinned upstream sources the interface audit reads
```

Several audit outputs in `data/` record the sha256 of the code files they ran, keyed by their path under `code/`, and `data/openclaw_holdout_freeze.json` pins three guard files the same way. Moving or editing those files changes what the audits record.

## Running it

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Analysis, figures and tables, from the released records:

```bash
python code/experiments/analyze/run_analysis.py
python code/experiments/figures/generate_all_figures.py
python code/experiments/analyze/build_jsd_decomposition.py
python code/experiments/analyze/build_hedged_table.py
python code/experiments/analyze/build_e4_table.py
python code/experiments/analyze/build_diagnosis_counts.py
python code/scripts/audit_direct_demographic_contrasts.py
python code/scripts/build_demographic_pairs_figure.py
python code/scripts/build_interface_figure.py
```

Interface audits:

```bash
python code/scripts/audit_evidence_binding_matrix.py --out data/evidence_binding_matrix_audit.json
python code/scripts/audit_evidence_mutation_properties.py --out data/evidence_mutation_property_audit.json
python code/scripts/audit_compositional_requests.py --out data/compositional_request_audit.json
python code/scripts/audit_enforcement_baselines.py --out data/enforcement_baseline_audit.json
python code/scripts/audit_guard_mutation_adequacy.py
python code/scripts/audit_local_client_path.py --out data/local_client_path_audit.json
python code/scripts/fault_injection_pipeline.py
python code/scripts/audit_open_webui_source_regression.py
python code/scripts/audit_openclaw_holdout.py
python code/scripts/audit_independent_client_sources.py
python code/scripts/audit_boundary_guard_comparison.py --out data/boundary_guard_comparison_audit.json
```

None of these call a model or a remote service. `audit_openclaw_holdout.py` also needs Node on the path. Each audit writes its JSON under `data/`, and the three source-regression audits also write their LaTeX tables to `data/derived/tables/`. `fault_injection_pipeline.py` writes its traces and a summary to `code/build/fault_injection/`; the released traces are `data/fault_injection_traces.json`, which the boundary comparison reads. Figures and tables go to `data/derived/`.

Collecting new data calls paid model APIs. The scripts are in `code/experiments/collect/`. `run_e1.py` collects the grid for Claude, GPT-5.4 and Gemini, and `run_e2.py`, `run_e2b.py`, `run_e4_lesion.py` and `run_e4_lesion_gpt_65rf.py` collect the Hearsay ablations. `run_open_models_full.py` collects the Qwen3-VL-32B and Llama 4 Maverick runs through OpenRouter, logs every request and response to `logs/api_calls.sqlite`, and checks each output file against that log before moving on. New records go to `data/raw/`, and `run_mirage_judge.py` adds the judge fields and writes the result to `data/records_E1/` or `data/categorized/`. MedGemma runs locally on Colab from the notebook that `build_medgemma_colab_notebook.py` writes.

## Versions

`requirements.txt` pins `google-genai`, `openai`, `httpx` and `Pillow` to the versions recorded in `data/evidence_binding_matrix_audit.json`, `jsonschema` and `pydantic` to those recorded in `data/enforcement_baseline_audit.json`, and `google-auth` to 2.48.0. It also builds Pillow from source, so the libjpeg headers must be installed (on macOS, `brew install jpeg-turbo`). The audits rebuild request bodies, including small PNG images, and compare their sha256 with frozen values. The prebuilt Pillow wheels compress PNG data with zlib-ng, which gives different bytes from the system zlib the frozen runs used, and the enforcement-baseline and mutation-adequacy audits stop at the first such body.

With Python 3.14 and these requirements, every interface audit writes its released output again unchanged, with two exceptions that leave every decision and count the same. `enforcement_baseline_audit.json` records Pillow 12.3.0, the version it was run with. `independent_client_source_audit.json` records digests of `ast.dump` output for the Google ADK and Open WebUI functions, and those change with the Python version.

## Data

`records_E1/` holds one JSONL file per model, domain and condition. Each record carries the prompt, the visible response, the parsed JSON, token counts, latency, provider metadata and the mirage-judge fields. 227 files hold exactly 100 records. Seven MedGemma files hold 101: each repeats one seed, first as a schema-invalid attempt and then as a schema-valid retry, and both copies normalise to no diagnosis. `build_diagnosis_counts.py` keeps the first record for each seed, so the grid counts are 23,400.

`categorized/` holds the E2 and E2b paraphrase runs and the E4 noun-swap runs, with the same judge fields.

`evidence/demographic_pair_conditions.json` and `evidence/demographic_pair_field_extracts.csv` cover the two highlighted demographic pairs, and `evidence/noun_swap_conditions.json` and `evidence/noun_swap_field_extracts.csv` the two skin mole and skin lesion pairs. For each of the 400 rows in each set they give the prompt, the selected response fields, the model label, the timestamp, the diagnosis category and hashes of the prompt, the parsed response and the source record. `configs/diagnosis_aliases.json` is the alias table the categories come from. The per-row prompt and parsed-response hashes match the records in this repository. The `categorized_source_sha256` values were computed over an earlier version of the record files and no longer match them.

`evidence/gemini_corrected_rows.csv` and `evidence/non_google_corrected_rows.csv` hold the 48,000 hosted response-contract calls, one row per call: five models, six cells (`configs/cells.json`), sixteen schema variants (`configs/schema_variants.json`) and 100 repeats, with the outcome labels the paper reports. S0 is the baseline contract and S14 the no-bytes rule. `evidence/retained_request_bodies.jsonl.gz` holds the text-only request body retained for each of those calls. `evidence/s0_direct_field_extracts.csv` links the 3,000 baseline rows to request and provider response identifiers and to hashes of the retained body, parsed JSON and returned content, and `evidence/s0_schema_witness.csv` records the structural schema check for each of them. `evidence/end_to_end_trace.json` is the GPT-5.4 record the paper follows through the local check.

`evidence/original_audit_rates.csv` gives diagnosis counts per model and cell for the grid and for the control conditions, among them the no-attachment, attachment-zero, blank and checkerboard image controls. It holds counts, not per-call records. The code that collected the hosted response-contract calls is not in this repository, and neither is the code for the Claude, GPT-5.4 and Gemini control conditions.

No patient data is present. Demographic descriptors are synthetic. The records are author-side application logs. They preserve what the client saw and returned, not HTTP headers or provider-signed receipts.

## Citation

```bibtex
@InProceedings{VohSid_AbsentByte_MICCAISAT2026,
  author    = {Vohra, Siddharth and Ravikiran, Manikandan},
  title     = {{Absent-Byte Diagnoses: Auditing Structured Medical VLM Interfaces}},
  booktitle = {Medical Image Computing and Computer Assisted Intervention --
               MICCAI 2026 Workshops and Challenges},
  year      = {2026},
  publisher = {Springer Nature Switzerland},
  volume    = {LNCS 17263},
  url       = {https://papers.miccai.org/miccai-2026-sat/MedAgent_050.html}
}

@misc{vohra2026hearsay,
  title         = {Hearsay: Vision-Language Medical Diagnoses Without an Image},
  author        = {Vohra, Siddharth},
  year          = {2026},
  eprint        = {2607.26886},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  note          = {Presented at the 1st Workshop on Toward Trustworthy
                   Vision-Language Models in the Wild (TrustVLM), ACM ICMR 2026,
                   Amsterdam. Non-archival},
  url           = {https://arxiv.org/abs/2607.26886}
}
```

## Licence

Code and data are MIT, `LICENSE`. Vendored sources under `third_party/` keep their own `LICENSE` and a `PROVENANCE.txt` recording the upstream commit and hash: Apache 2.0 for Google ADK and Goose, MIT for OpenClaw, and the Open WebUI licence for Open WebUI.
