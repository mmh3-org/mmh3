BLOOD ?= blood
PYTHON ?= python3
NVCC ?= nvcc
CUDA_HOME ?= /usr/local/cuda
CUDA_ARCH ?= sm_80
OUT ?= build
RDMA ?= unavailable
GPU := engine/models/h3gpu
RUNTIME := $(GPU)/lib/libmmh3gpu.a
METAL := ../crates/mmh3-metal
CUDA := h3cuda/graph
CUDA_KERNELS := ../crates/mmh3-cuda/kernels
MODEL_OPS := $(METAL)/kernels/ops.metal engine/models/h3audio/prepare.metal \
             engine/models/h3reference/prepare.metal engine/models/h3upscale/layout.metal
HOST_TESTS := h3numeric h3graph h3cpu h3gpu h3linear h3attn h3vae h3dwd h3audio h3qwen h3reference h3upscale \
              h3veda h3file h3sampler h3layout h3cli h3wire h3picture h3tokens h3net h3server \
              h3media h3codec h3shard h3proof h3tools h3lead h3

.PHONY: all app lead lead-test tools check test host-test probe
all: app tools

app: $(RUNTIME) codecs | $(OUT)
	$(BLOOD) build h3.main --release -o "$(OUT)/mmh3-blood"

lead: | $(OUT)
	$(BLOOD) build h3lead.cli.main --release -o "$(OUT)/mmh3-lead-blood"

lead-test:
	$(BLOOD) test h3lead --timeout 60

tools: $(RUNTIME) codecs | $(OUT)
	$(BLOOD) build h3tools.main --release -o "$(OUT)/mmh3-tools-blood"

.PHONY: codecs
codecs:
	$(MAKE) -C engine/models/h3codec

check:
	$(BLOOD) check
	$(BLOOD) lint

test: $(RUNTIME) codecs
	$(BLOOD) test $(HOST_TESTS) --timeout 180
	BLOOD="$(BLOOD)" bash h3rdma/test-mesh.sh

.PHONY: sparse-host-test
sparse-host-test: | $(OUT)
	$(CXX) -DMMH3_FP8_SM=0 -std=c++17 -Wall -Wextra -Werror -I$(CUDA)/ops/tests -I$(CUDA_KERNELS) $(CUDA)/tests/sparse.cpp -o $(OUT)/sparse-test
	$(OUT)/sparse-test
	$(CXX) -DMMH3_FP8_SM=89 -std=c++17 -Wall -Wextra -Werror -I$(CUDA)/ops/tests -I$(CUDA_KERNELS) $(CUDA)/tests/sparse.cpp -o $(OUT)/sparse-fp8-test
	$(OUT)/sparse-fp8-test

.PHONY: ops-host-test
ops-host-test: | $(OUT)
	mkdir -p $(OUT)/host-ops
	$(PYTHON) $(CUDA)/ops/generate.py $(OUT)/host-ops/ops.cu
	$(CXX) -std=c++17 -I$(CUDA)/ops/tests -I$(OUT)/host-ops $(CUDA)/ops/tests/host.cpp -o $(OUT)/ops-test
	$(OUT)/ops-test

host-test: sparse-host-test ops-host-test | $(OUT)
	$(CXX) -std=c++17 -Wall -Wextra -Werror $(CUDA)/tests/bf16.cpp -o $(OUT)/bf16-test
	$(OUT)/bf16-test
	$(CXX) -DMMH3_FP8_SM=89 -std=c++17 -Wall -Wextra -Werror -I$(CUDA)/ops/tests -I$(CUDA_KERNELS) $(CUDA)/tests/quantized.cpp -o $(OUT)/quantized-test
	$(OUT)/quantized-test
	$(CXX) -DMMH3_FP8_SM=0 -std=c++17 -Wall -Wextra -Werror -I$(CUDA)/ops/tests -I$(CUDA_KERNELS) $(CUDA)/tests/quantized.cpp -o $(OUT)/quantized-disabled-test
	$(OUT)/quantized-disabled-test
	$(CXX) -std=c++17 -Wall -Wextra -Werror -I$(CUDA)/ops/tests -I$(CUDA_KERNELS) $(CUDA)/tests/device.cpp -o $(OUT)/device-test
	$(OUT)/device-test
	$(MAKE) -C engine/models/h3codec test-abi test-native
	$(CXX) -std=c++17 -Wall -Wextra -Werror $(CUDA)/tests/video.cpp -o $(OUT)/video-test
	$(OUT)/video-test
	BLOOD="$(BLOOD)" bash h3cuda/test-host.sh
	BLOOD="$(BLOOD)" bash h3rdma/test-host.sh

probe: $(RUNTIME) codecs | $(OUT)
	$(BLOOD) build h3gpu.probe.main --release -o "$(OUT)/probe"
	"$(OUT)/probe" $(METAL)/kernels/ops.metal $(METAL)/kernels/matmul.metal
	$(BLOOD) build h3.probe.main --release -o "$(OUT)/worker-probe"
	"$(OUT)/worker-probe"

$(OUT) $(GPU)/lib:
	mkdir -p "$@"

ifeq ($(shell uname -s),Darwin)
.PHONY: metal-test
metal-test: probe | $(OUT)
	xcrun swiftc -target "$(shell uname -m)-apple-macosx15.0" -parse-as-library -O \
	    $(METAL)/native/runtime.swift $(GPU)/storage.swift $(GPU)/tests/StorageLifetime.swift \
	    -o "$(OUT)/storage-lifetime"
	"$(OUT)/storage-lifetime"

$(RUNTIME): $(METAL)/native/runtime.swift $(GPU)/storage.swift | $(GPU)/lib
	xcrun swiftc -target "$(shell uname -m)-apple-macosx15.0" -parse-as-library \
	    -emit-library -static -O -module-name H3GraphRuntime $^ -o "$@"
else
RDMA_DIR := $(abspath $(OUT))/rdma-$(RDMA)
export LIBRARY_PATH := $(RDMA_DIR):$(CUDA_HOME)/lib64$(if $(LIBRARY_PATH),:$(LIBRARY_PATH))
app tools test probe lead lead-test: $(RDMA_DIR)/libh3rdma.a

# The test runner can launch a binary without the build environment. Link
# the bridge into the executable and leave only the system verbs dependency.
ifeq ($(RDMA),verbs)
$(RDMA_DIR)/libh3rdma.a: h3rdma/bridge.c ../crates/mmh3-rdma/src/rdma.c
	mkdir -p "$(RDMA_DIR)"
	$(CC) -std=c11 -D_POSIX_C_SOURCE=200809L -DH3RDMA_VERBS -O2 -fPIC -c "$<" -o "$(RDMA_DIR)/bridge.o"
	$(AR) rcs "$(RDMA_DIR)/libh3rdma_verbs.a" "$(RDMA_DIR)/bridge.o"
	printf '%s\n' 'INPUT(-lh3rdma_verbs -libverbs)' > "$@"
else ifeq ($(RDMA),unavailable)
$(RDMA_DIR)/libh3rdma.a: h3rdma/bridge.c
	mkdir -p "$(RDMA_DIR)"
	$(CC) -std=c11 -O2 -fPIC -c "$<" -o "$(RDMA_DIR)/bridge.o"
	$(AR) rcs "$@" "$(RDMA_DIR)/bridge.o"
else
$(error RDMA must be unavailable or verbs)
endif

GENCODE := -gencode=arch=$(patsubst sm_%,compute_%,$(CUDA_ARCH)),code=$(CUDA_ARCH)
NVFLAGS := -std=c++17 -O2 -arch=$(CUDA_ARCH) -Xcompiler=-fPIC
OBJ := $(OUT)/$(CUDA_ARCH)
OBJECTS := $(addprefix $(OBJ)/,runtime.o ops.o attention.o gemm.o video.o bench_memory.o mma_peak.o)
OBJECTS += $(OBJ)/bf16.o $(OBJ)/native_attention.o $(OBJ)/native_qk_norm.o $(OBJ)/quantized.o
OBJECTS += $(OBJ)/sparse.o $(OBJ)/native_sparse_attention.o $(OBJ)/native_vsa_attention.o

FP8_SM := $(shell echo "$(CUDA_ARCH)" | sed -En 's/^sm_(89|9[0-9]|[1-9][0-9]{2,})[af]?$$/\1/p')
ifneq ($(FP8_SM),)
OBJECTS += $(OBJ)/native_quantized_attention.o $(OBJ)/native_attention_inputs.o
endif

$(OBJ):
	mkdir -p "$@"

$(OUT)/ops.cu: $(CUDA)/ops/generate.py $(wildcard $(CUDA)/ops/*.cuh) $(MODEL_OPS) | $(OUT)
	$(PYTHON) $(CUDA)/ops/generate.py "$@"

$(OBJ)/ops.o: $(OUT)/ops.cu | $(OBJ)
	$(NVCC) $(NVFLAGS) -c "$<" -o "$@"

$(OBJ)/attention.o: $(CUDA)/attention/attention.cu | $(OBJ)
	$(NVCC) $(NVFLAGS) -c "$<" -o "$@"

$(OBJ)/quantized.o $(OBJ)/sparse.o: $(OBJ)/%.o: $(CUDA)/attention/%.cu $(CUDA)/attention/quantized_workspace.cuh $(CUDA)/launch.h $(CUDA_KERNELS)/tensor_core.cuh $(CUDA_KERNELS)/attention_workspace.cuh | $(OBJ)
	$(NVCC) $(NVFLAGS) -DMMH3_FP8_SM=$(or $(FP8_SM),0) $(if $(filter %a,$(CUDA_ARCH)),-DMMH3_EXACT_SM) \
	    -I$(CUDA_KERNELS) -c "$<" -o "$@"

$(OBJ)/bf16.o: $(CUDA)/attention/bf16.cu $(CUDA)/launch.h $(CUDA_KERNELS)/tensor_core.cuh | $(OBJ)
	$(NVCC) $(NVFLAGS) -I$(CUDA_KERNELS) -c "$<" -o "$@"

# Pre-TMA PTX would JIT trap instructions on devices that select TMA at runtime.
$(OBJ)/native_%.o: $(CUDA_KERNELS)/%.cu $(wildcard $(CUDA_KERNELS)/*.cuh) | $(OBJ)
	$(if $(filter sm_%,$(CUDA_ARCH)),,$(error CUDA_ARCH must be a machine target such as sm_89))
	$(NVCC) -std=c++17 -O3 -lineinfo -Xcompiler=-fPIC \
	    $(GENCODE) -c "$<" -o "$@"

$(OBJ)/gemm.o: $(CUDA)/gemm/gemm.cu | $(OBJ)
	$(NVCC) $(NVFLAGS) -c "$<" -o "$@"

$(OBJ)/bench_memory.o $(OBJ)/mma_peak.o: $(OBJ)/%.o: $(CUDA_KERNELS)/%.cu $(CUDA_KERNELS)/bench_common.cuh | $(OBJ)
	$(NVCC) $(filter-out -O2,$(NVFLAGS)) -O3 -lineinfo -c "$<" -o "$@"

$(OBJ)/%.o: $(CUDA)/%.cu $(CUDA)/launch.h $(CUDA)/video.h | $(OBJ)
	$(NVCC) $(NVFLAGS) -c "$<" -o "$@"

.PHONY: force
$(RUNTIME): $(OBJECTS) force | $(GPU)/lib
	@set -e; archive="$@.$$$$"; trap 'rm -f "$$archive"' EXIT; \
	    $(AR) rcs "$$archive" $(OBJECTS); mv "$$archive" "$@"
endif
