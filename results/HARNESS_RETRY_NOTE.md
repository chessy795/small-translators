# Cloud runner retry rule (for the Paper 2 methods section), 2026-12-07
`claude -p` sometimes returned something other than a translation: leaked harness tags
(<reasoning_effort>, <thinking_mode>, <message_conformity>, <invoke name="StructuredOutput">, <system-reminder>),
scratch notes ("案: Flake = Jeff Flake."), our own <translation_request> wrapper echoed back, a note about the
"system prompt", or mojibake (UTF-8 decoded with the wrong codepage). run_opus.py / run_haiku.py now treat these
as malformed API replies and retry (malformed()). Removed rows are kept in run/*-malformed-removed.jsonl.
Retried: Opus 5.5 medium 12 rows (10 zh->en), Haiku 5.5 xhigh 6 rows. Ordinary model errors (echoing English,
Simplified in zh_TW, chatter) were NOT retried and count against the model.
Effect: Opus 0.8681 -> 0.8715 (zh->en 0.8520 -> 0.8672); Haiku 0.8517 -> 0.8544.
