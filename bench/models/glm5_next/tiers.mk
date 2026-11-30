# The iteration tiers' settings for GLM-5.3-Flash (included by the Makefile for FAMILY=glm5_next;
# docs/maintainer/round-bench.md). Production's artifacts (configs/GLM-5.3-Flash.toml).
ARTIFACT   ?= $(MODELS)/GLM-5.3-Flash-Uncensored-NVFP4-Infernix.infernix
DRAFTER    ?= $(MODELS)/GLM-5.3-Flash-DFlash2-Infernix.infernix
T3_CONFIG  ?= configs/GLM-5.3-Flash.toml
PLACEMENTS ?= vram=39%,ram=61%
MODEL_ENV   = INFERNIX_GLM_ARTIFACT=$(ARTIFACT) INFERNIX_GLM_DRAFT=$(DRAFTER)
ROUND_ARGS  = --artifact $(ARTIFACT) --draft $(DRAFTER)
# The golden shapes: plain rounds of one, two, four and six rows (production's 6-lane cap), and a
# one-row round drafting three tokens. T1_EXACT is empty: both fast paths (expert-a4-residual on
# NVFP4 and ggml-bf16-prefill on GGUF) touch wide prefill alone and leave decode rounds bit-exact;
# the round bench reports no device speed of light (the experts are tiered), so SWEEP does not run.
T1_FAST    := 1x1,2x1,4x1,6x1,1x4
T1_EXACT   :=
SWEEP_SHAPE    ?= 1x1,6x1
SWEEP_CONTEXTS ?= 1024
SWEEP_CHUNK    ?= 4096
