# Campaign expectations (AEB surrogate)

`*.toml` files in this folder map recordings to a campaign type and an expectation. A normal labelling / data-collection
drive is KNOWN-NEGATIVE: every AEB activation on it points to a wrong prediction. Precedence (later wins): default
`unknown`, these files, the per-run setting (`EVAL_AEB_EXPECT` / `--expect`), a per-sequence sidecar CSV.

```toml
[[rule]]
campaign = "labelling_drive"        # free text, shown in the report
expect = "none"                     # none | unknown | activation
match = ["scene:*labelling*", "seq:*"]   # field:fnmatch-pattern, any one matches (fields: run, seq, seq_name, scene_id, scene_file, drive)
```

No real recording names belong in this repository: put your own rules in a git-ignored `local_*.toml` here.
