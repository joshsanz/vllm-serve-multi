# NemoChonk (Mistral 5 Nano) vLLM fork, "triton" variant: SPARSE_MQA runs the
# Triton kernels. Mirrors the model card's VLLM_USE_PRECOMPILED=1 install: the
# fork is upstream vLLM 5443de9 plus Python-only changes (no csrc/ changes), so
# we overlay its vllm/ tree onto the matching upstream nightly image, which
# already carries the compiled extensions, torch 2.14+cu132 and FlashInfer
# 0.7.6.post1 (incl. sm121a JIT cache).
#
#   docker build -t nemochonk-nano:triton .
ARG BASE=vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2
ARG FORK_REF=16916ca8d880553d3fa46e40715654c1b6d2f2c3

FROM ${BASE}
ARG FORK_REF
ADD --keep-git-dir=false https://github.com/mistral/Mistral5-NemoChonk-Preview.git#${FORK_REF} /tmp/fork

COPY patches /tmp/patches

# Fork requires mistral_common >= 2.0.0rc1 (image has 1.13.x). Copy .py/.json
# etc. over the installed package; the compiled .so files only exist in the
# installed tree, so they survive the merge.
RUN set -eux; \
    SP=$(python3 -c "import vllm,os;print(os.path.dirname(vllm.__file__))"); \
    pip install --no-cache-dir --pre 'mistral_common[image]>=2.0.0rc1'; \
    cp -a /tmp/fork/vllm/. "$SP"/; \
    rm -rf /tmp/fork; \
    python3 /tmp/patches/sm12x.py "$SP"; \
    find "$SP" -name __pycache__ -prune -exec rm -rf {} +; \
    rm -rf /tmp/patches
