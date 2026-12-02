CXX ?= clang++
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  LIB_EXT = dylib
  SHARED_FLAGS = -dynamiclib
else
  LIB_EXT = so
  SHARED_FLAGS = -shared
endif

CXXFLAGS = -O2 -std=c++17 -Wall -Wextra -fPIC -DSHRIKEFLY_HOST_BUILD=1
SRC_DIR = ../shrike_fly/src
SRCS = \
	$(SRC_DIR)/graph.cpp \
	$(SRC_DIR)/sensory.cpp \
	$(SRC_DIR)/decoder.cpp \
	$(SRC_DIR)/lif_kernel.cpp \
	$(SRC_DIR)/model_loader.cpp \
	$(SRC_DIR)/protocol.cpp \
	host_bridge.cpp

TARGET = ../../build/libshrikefly_host.$(LIB_EXT)

all: $(TARGET)

$(TARGET): $(SRCS) ../shrike_fly/include/*.h
	@mkdir -p ../../build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(SRCS) -o $(TARGET)

clean:
	rm -f $(TARGET)
