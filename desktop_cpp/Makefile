CFLAGS := -O2 -std=c++17 -Wall -Wextra -MMD -MP -DSHRIKEFLY_HOST_BUILD=1 -DGL_SILENCE_DEPRECATION
IMGUI_DIR := third_party/imgui
FW_DIR := ../firmware/shrike_fly

INCLUDES := -Isrc -I$(IMGUI_DIR) -I$(IMGUI_DIR)/backends -Ithird_party/json -I$(FW_DIR)/include
FRAMEWORKS := -framework Cocoa -framework OpenGL -framework IOKit -framework GameController

CPP_SRCS := \
	src/serial_transport.cpp \
	src/lab_state.cpp \
	src/gl_viewports.cpp \
	src/ui_panels.cpp \
	$(FW_DIR)/src/protocol.cpp \
	$(FW_DIR)/src/model_loader.cpp \
	$(FW_DIR)/src/graph.cpp \
	$(FW_DIR)/src/decoder.cpp \
	$(IMGUI_DIR)/imgui.cpp \
	$(IMGUI_DIR)/imgui_draw.cpp \
	$(IMGUI_DIR)/imgui_tables.cpp \
	$(IMGUI_DIR)/imgui_widgets.cpp \
	$(IMGUI_DIR)/backends/imgui_impl_opengl3.cpp

OBJC_SRCS := \
	src/main.mm \
	$(IMGUI_DIR)/backends/imgui_impl_osx.mm

OUT_BIN := ../build/ShrikeFlyControl

OBJS := $(patsubst %.cpp,build/%.o,$(CPP_SRCS)) $(patsubst %.mm,build/%.o,$(OBJC_SRCS))
DEPS := $(OBJS:.o=.d)

all: $(OUT_BIN)

-include $(DEPS)

build/%.o: %.cpp
	@mkdir -p $(dir $@)
	clang++ $(CFLAGS) $(INCLUDES) -c $< -o $@

build/%.o: %.mm
	@mkdir -p $(dir $@)
	clang++ $(CFLAGS) -ObjC++ -fobjc-arc -Wno-deprecated-declarations $(INCLUDES) -c $< -o $@

$(OUT_BIN): $(OBJS)
	@mkdir -p $(dir $@)
	clang++ $(CFLAGS) $(OBJS) $(FRAMEWORKS) -o $@

clean:
	rm -rf build $(OUT_BIN)
