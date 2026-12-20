# DeepSeek-V4.1 iteration tier settings (included by the Makefile for FAMILY=deepseek_v41).
ARTIFACT   ?= $(MODELS)/DeepSeek-V4.1-Flash-2.5bpw.infernix
DRAFT      ?= $(MODELS)/DeepSeek-V4.1-Flash-2.5bpw.dspark.infernix
T3_CONFIG  ?= configs/DeepSeek-V4.1-Flash-2.5bpw.toml
PLACEMENTS ?= vram=48%,ram=52%
MODEL_ENV   = INFERNIX_DEEPSEEK_ARTIFACT=$(ARTIFACT) INFERNIX_DEEPSEEK_DRAFT=$(DRAFT)
ROUND_ARGS  = --artifact $(ARTIFACT)
T1_FAST    := 1x1,2x1,4x1,6x1
SWEEP_SHAPE    ?= 1x1,6x1
SWEEP_CONTEXTS ?= 1024
SWEEP_CHUNK    ?= 1024
