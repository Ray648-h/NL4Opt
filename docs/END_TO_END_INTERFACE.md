# Cloud pipeline

From /home/easyai/nl4opt/NL4Opt use ../nl4opt-ner/bin/python scripts/phase10_train.py after the XLM-R-large smoke. Use CUBLAS_WORKSPACE_CONFIG=:4096:8 and HF_HUB_OFFLINE=1 with local xlm-roberta-large assets. Run bash scripts/phase10_cloud.sh once best.txt exists. The shell switches to ../LLM4OR for the Phase 9 model loader and BART cache. Keep both checkouts and environments.

The reader receives original nonblank tokens with dummy O labels. First-subword BIO tags are restored to document token positions. Unknown confidence stays null. Offsets are half-open in characters and inclusive in token indices. Only predicted directions control prompt count. Variable indices use normalized surface identity, so singular/plural aliases can split. Missing prompts yield an empty prediction list.

The generation CLI recomputes spans from BIO. Raw XML, diagnostic token IDs, predicted mapping and predicted canonical forms are retained. The independent score CLI reads frozen predictions and all 99 JSON references, using the official mapping during scoring. The score therefore measures XML under official alignment. It does not establish independent variable grounding.

The adapted CRF supports top-1 only. Future CRF marginal, OOF fold ID and n-best sequence metadata can travel alongside BIO without changing this baseline.
