# Infernix Decode Corpus

`infernix-decode-v1` is a 4-domain evaluation corpus independent of the prefill corpus
`ninfer-ppl-1m-v1` (zero overlapping text). It holds four UTF-8 streams, one per domain:

| Domain | Source | Size |
|---|---|---:|
| `pg19` | PG-19 test and validation books the prefill corpus does not use | 5.7 MB |
| `wikitext` | WikiText-103 raw validation (the prefill corpus uses the test split) | 1.1 MB |
| `zhwiki` | Chinese Wikipedia articles of at least 2,000 characters the prefill corpus does not use | 4.3 MB |
| `sglang` | SGLang runtime sources (`python/sglang/srt`) | 4.6 MB |

Each stream is sized to about 1.3 million Qwen3.8 tokens and can be scored with
`infernix-perplexity --text` ([guide](../../../docs/perplexity.md)).

`manifest.json` records the streams. `provenance/*.jsonl` records each stream's source and pinned
revision, the selection rule, and every part in order with its byte length. See
`THIRD_PARTY_NOTICES.md` before redistributing the corpus. Tokenizer identity and exact token
counts are not part of the corpus contract; a changed corpus uses a new corpus identity.
