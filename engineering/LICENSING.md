# Attribution and redistribution boundaries

The root vLLM/RDNA history retains Apache-2.0, original copyright headers,
third-party notices and attribution. The IQ dequantization math and tables
derive from llama.cpp b11870 (ggml authors), MIT; the full notice is retained in
`production/NOTICE` and the older `contrib/deepseek-v41/NOTICE`.

The experimental branch includes Tencent AngelSpec at
`9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee`, retaining its complete LICENSE
(Apache-2.0 plus the listed MIT components and third-party notices).
Original implementation headers remain in copied source. Publication changes
to path literals are enumerated by original/published hash pairs; this is not
an assertion that relocated source has been requalified on GPU.

No model weights, GGUF, Engram data, captured production tensors or private
prompt/completion corpora are redistributed. Model cards identify separate
model terms (the local drafter card records Apache-2.0; the assembled dense
checkpoint card records MIT). These labels do not replace checking the actual
external model licence at its pinned revision before download or redistribution.
Exact original target and assembled-dense distribution revisions remain
unresolved; downloads must not be advertised as exact production recovery until
that provenance is resolved. No questionable weight material is uploaded.

Historical local Git commits containing private result payloads are represented
by source hashes and commit metadata instead of blindly mirroring their Git
objects. Existing public upstream and repository history is preserved unchanged.
