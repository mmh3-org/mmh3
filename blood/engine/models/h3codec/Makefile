ROOT ?= ../../../..
LIB := lib/libh3codec.a
SWIFT := xcrun swiftc -target $(shell uname -m)-apple-macosx15.0 -parse-as-library -module-cache-path lib/modules
SOURCES := lib/NV12.swift lib/Decoder.swift lib/Encoder.swift $(addprefix macos/,Bridge.swift Input.swift Output.swift Colour.swift)

all: $(LIB)

lib:
	mkdir -p $@

ifeq ($(shell uname -s),Darwin)
lib/NV12.swift: $(ROOT)/crates/mmh3-output-videotoolbox/kernels/nv12.metal | lib
	(printf 'let nv12Source = #"""\n'; sed -n 'p' $<; printf '"""#\n') > $@

lib/Decoder.swift: $(ROOT)/crates/mmh3-input-videotoolbox/native/runtime.swift | lib
	cp $< $@
lib/Encoder.swift: $(ROOT)/crates/mmh3-output-videotoolbox/native/runtime.swift | lib
	cp $< $@
lib/png.o: native/png.cpp | lib
	xcrun clang++ -target $(shell uname -m)-apple-macosx15.0 -std=c++17 -O3 -ffp-contract=off -c $< -o $@
lib/libh3vt.a: $(SOURCES)
	$(SWIFT) -emit-library -static -O -module-name H3VT $^ -o $@
$(LIB): lib/libh3vt.a lib/png.o
	rm -f $@
	xcrun libtool -static -o $@ $^
test-native: $(SOURCES) macos/Tests.swift
	$(SWIFT) $^ -o lib/tests
	lib/tests
else
$(LIB): lib/bridge.o lib/encode.o lib/decode.o lib/png.o
	rm -f $@
	$(AR) rcs $@ $^
lib/png.o: native/png.cpp | lib
	$(CXX) $(FLAGS) -c $< -o $@
test-native: test-nvidia
endif

DEC := $(ROOT)/crates/mmh3-input-nvdec/native
ENC := $(ROOT)/crates/mmh3-output-nvenc/native
FLAGS := -std=c++17 -O2 -fPIC -ffp-contract=off -I$(DEC) -I$(ENC) $(CXXFLAGS)
lib/%.o: nvidia/%.cpp nvidia/media.hpp | lib
	$(CXX) $(FLAGS) -c $< -o $@

lib/decode.o: $(DEC)/nvdec.cpp $(wildcard $(DEC)/*.h)
lib/encode.o: $(ENC)/nvenc.cpp $(ENC)/nvEncodeAPI.h $(DEC)/dynlink_cuda.h
lib/decode.o lib/encode.o: nvidia/cuda.hpp
lib/nvidia-tests: nvidia/tests.cpp nvidia/bridge.cpp nvidia/media.hpp lib/encode.o lib/decode.o
	$(CXX) $(FLAGS) nvidia/tests.cpp lib/encode.o lib/decode.o -ldl -o $@

test-nvidia: lib/nvidia-tests
	lib/nvidia-tests

.PHONY: all test-native test-nvidia

NM ?= nm
test-abi: $(LIB)
	@for name in apple read copy close write write_yuv write_device png_rows write_png; do \
		$(NM) -g $(LIB) | grep -Eq " T _?h3codec_$$name$$" || exit 1; \
	done

CROSS ?= aarch64-linux-gnu-
CROSS_CXX ?= $(CROSS)g++
CROSS_LIBS ?= -ldl -lz
test-cross: | lib
	mkdir -p lib/cross
	for source in bridge encode decode; do \
		$(CROSS_CXX) $(FLAGS) -c nvidia/$$source.cpp -o lib/cross/$$source.o || exit 1; \
	done
	$(CROSS_CXX) $(FLAGS) -c native/png.cpp -o lib/cross/png.o
	$(CROSS_CXX) -shared -Wl,-z,defs lib/cross/*.o $(CROSS_LIBS) -o lib/cross/libh3codec.so

.PHONY: test-abi test-cross
