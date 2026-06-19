# Lexical Resources Plan

This experimental branch should add only high-precision lexical resources. Do not download large resources automatically and do not enable this branch by default.

## First Recommended Resource

`wikidata_aliases_it.tsv`

Why:

- Italian aliases for entities, people, places, works, organizations, and concepts.
- Useful variants that often do not appear as simple corpus patterns.
- High precision compared with raw co-occurrence from large corpora.

Expected formats:

```text
term<TAB>alias<TAB>source<TAB>weight
```

or:

```text
qid<TAB>label<TAB>alias<TAB>lang
```

Put the file here:

```text
data/lexical_resources/wikidata_aliases_it.tsv
```

Then ingest:

```bash
.venv/bin/python scripts/prepare_lexical_resources.py \
  --resources-dir data/lexical_resources \
  --output data/lexical_resources/lexical_resources.sqlite \
  --report diagnostics/lexical_resources_inventory.json
```

## Next Resources

- `italian_collocations.tsv`
- `idioms_it.tsv`
- `dbpedia_labels_it.tsv`
- `wiktionary_it_terms.jsonl`

Suggested formats:

```text
left_term<TAB>relation<TAB>right_term<TAB>weight<TAB>evidence
```

or for aliases:

```text
term<TAB>alias<TAB>source<TAB>weight
```

## Methodological Notes

- Do not use test data while building or validating lexical resources.
- Do not replace PAISA/Wikipedia evidence; lexical resources are additive.
- Promote a lexical resource only after validation-only evaluation improves the experimental branch without hurting Top1/MRR/Top5/Top10 in a meaningful way.
