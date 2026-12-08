"""Names shared by the torch modules (codec, longqa, agent) and the torch-free ones (controller, dynsim, analyze),
defined once here so the torch-free side never has to import torch to get them."""

# position-dropping formats for the causal test (kvnet.codec): the midterm's three, and the size-matched controls
DROP = ("kv_drop_critic", "kv_drop_planner", "kv_drop_prompts", "kv_drop_random", "kv_drop_randspan")
RANDOM_DROP = ("kv_drop_random", "kv_drop_randspan")  # size-matched controls: positions depend on the seed

# long-document QA (kvnet.longqa): GSM8K's lossy methods on the document's cache (kvnet.codec), and document-length
# buckets in tokens, [lo, hi)
DOC_LOSSY = ("doc_kv_int8", "doc_kv_int4", "doc_kv_topk")
LONGQA_BUCKETS = ((1000, 2000), (2000, 4000), (4000, 8000), (8000, 16001))
