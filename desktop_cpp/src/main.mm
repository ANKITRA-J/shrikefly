#import <Cocoa/Cocoa.h>
#import <OpenGL/gl3.h>
#include <mach-o/dyld.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "imgui.h"
#include "imgui_impl_opengl3.h"
#include "imgui_impl_osx.h"

#include "gl_viewports.hpp"
#include "lab_state.hpp"
#include "ui_panels.hpp"

namespace {

struct LaunchOptions {
    std::string root_dir;
    std::string port;
    std::string replay_path;
    std::string screenshot_path;
    int screenshot_frames = 75;
    int trigger_predator_frame = -1;
    int trigger_stroke_frame = -1;
};

bool has_project_assets(const std::filesystem::path& p) {
    return std::filesystem::exists(p / "build" / "model_q8v16.sfly") &&
           std::filesystem::exists(p / "build" / "brain_3d.json");
}

std::string resolve_project_root(const std::string& override_root) {
    if (!override_root.empty() && has_project_assets(override_root)) {
        return std::filesystem::weakly_canonical(override_root).string();
    }
    std::filesystem::path cwd = std::filesystem::current_path();
    for (int depth = 0; depth < 4; depth++) {
        if (has_project_assets(cwd)) {
            return std::filesystem::weakly_canonical(cwd).string();
        }
        if (!cwd.has_parent_path()) break;
        cwd = cwd.parent_path();
    }
    char exe_buf[4096];
    uint32_t exe_sz = sizeof(exe_buf);
    if (_NSGetExecutablePath(exe_buf, &exe_sz) == 0) {
        std::filesystem::path p = std::filesystem::path(exe_buf).parent_path();
        for (int depth = 0; depth < 4; depth++) {
            if (has_project_assets(p)) {
                return std::filesystem::weakly_canonical(p).string();
            }
            if (!p.has_parent_path()) break;
            p = p.parent_path();
        }
    }
    return std::filesystem::current_path().string();
}

void write_ppm_snapshot(const std::string& path, int width, int height) {
    if (width <= 0 || height <= 0) return;
    std::vector<uint8_t> rgba(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());

    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) return;
    char hdr[64];
    int hlen = std::snprintf(hdr, sizeof(hdr), "P6\n%d %d\n255\n", width, height);
    out.write(hdr, hlen);

    std::vector<uint8_t> row(static_cast<size_t>(width) * 3u);
    for (int y = height - 1; y >= 0; y--) {
        const uint8_t* src = rgba.data() + static_cast<size_t>(y) * static_cast<size_t>(width) * 4u;
        for (int x = 0; x < width; x++) {
            row[x * 3 + 0] = src[x * 4 + 0];
            row[x * 3 + 1] = src[x * 4 + 1];
            row[x * 3 + 2] = src[x * 4 + 2];
        }
        out.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size()));
    }
}

LaunchOptions g_opts;
sf_app::LabState g_lab;
sf_app::GlViewports g_viewports;
bool g_initialized = false;

}  // namespace

@interface ShrikeOpenGLView : NSOpenGLView {
    NSTimer* _animTimer;
    std::chrono::steady_clock::time_point _lastTime;
    int _frameCount;
}
- (void)shutdownEngine;
@end

@implementation ShrikeOpenGLView

- (BOOL)acceptsFirstResponder {
    return YES;
}

- (void)prepareOpenGL {
    [super prepareOpenGL];
    [[self openGLContext] makeCurrentContext];

    GLint swapInterval = 1;
    [[self openGLContext] setValues:&swapInterval forParameter:NSOpenGLContextParameterSwapInterval];

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.IniFilename = nullptr;

    sf_app::apply_scientific_theme();
    ImGui_ImplOSX_Init(self);
    ImGui_ImplOpenGL3_Init("#version 150");

    if (!g_lab.load_assets(g_opts.root_dir)) {
        std::fprintf(stderr, "Failed to load connectome assets from %s\n", g_opts.root_dir.c_str());
    }
    if (!g_opts.replay_path.empty()) {
        g_lab.load_replay_file(g_opts.replay_path);
    } else if (!g_lab.connect_hardware(g_opts.port)) {
        g_lab.ui_status = "USB offline - connect board or load a log";
    }

    if (!g_viewports.init(g_lab)) {
        std::fprintf(stderr, "Failed to initialize OpenGL 3.2 shaders/FBOs\n");
    }

    _lastTime = std::chrono::steady_clock::now();
    _frameCount = 0;
    g_initialized = true;

    _animTimer = [NSTimer timerWithTimeInterval:(1.0 / 60.0)
                                         target:self
                                       selector:@selector(onTick:)
                                       userInfo:nil
                                        repeats:YES];
    [[NSRunLoop currentRunLoop] addTimer:_animTimer forMode:NSRunLoopCommonModes];
}

- (void)reshape {
    [super reshape];
    [[self openGLContext] update];
}

- (void)onTick:(NSTimer*)timer {
    (void)timer;
    [self renderFrame];
}

- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    if (g_initialized) {
        [self renderFrame];
    }
}

- (void)renderFrame {
    if (!g_initialized) return;
    [[self openGLContext] makeCurrentContext];

    auto now = std::chrono::steady_clock::now();
    float dt = std::chrono::duration<float>(now - _lastTime).count();
    _lastTime = now;
    dt = std::clamp(dt, 0.001f, 0.05f);

    if (g_opts.trigger_predator_frame >= 0 && _frameCount == g_opts.trigger_predator_frame) {
        g_lab.launch_predator(g_lab.selected_attack_angle_deg, g_lab.predator_speed, g_lab.predator_radius);
    }
    if (g_opts.trigger_stroke_frame >= 0 && _frameCount == g_opts.trigger_stroke_frame) {
        g_lab.trigger_stroke(g_lab.selected_stroke);
    }

    g_lab.update(dt);

    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplOSX_NewFrame(self);
    ImGui::NewFrame();

    NSRect bounds = [self bounds];
    NSRect backing = [self convertRectToBacking:bounds];
    float dpi_scale = (bounds.size.width > 0.0)
                          ? static_cast<float>(backing.size.width / bounds.size.width)
                          : 1.0f;

    sf_app::draw_control_center(g_lab, g_viewports, dpi_scale);

    ImGui::Render();

    int fb_w = std::max(1, static_cast<int>(backing.size.width));
    int fb_h = std::max(1, static_cast<int>(backing.size.height));
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, fb_w, fb_h);
    glDisable(GL_SCISSOR_TEST);
    glClearColor(0.035f, 0.051f, 0.090f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

    _frameCount++;
    if (!g_opts.screenshot_path.empty() && _frameCount >= g_opts.screenshot_frames) {
        glFinish();
        write_ppm_snapshot(g_opts.screenshot_path, fb_w, fb_h);
        g_opts.screenshot_path.clear();
        [[self openGLContext] flushBuffer];
        [self shutdownEngine];
        [NSApp terminate:nil];
        return;
    }

    [[self openGLContext] flushBuffer];
}

- (void)shutdownEngine {
    if (!g_initialized) return;
    g_initialized = false;
    if (_animTimer) {
        [_animTimer invalidate];
        _animTimer = nil;
    }
    [[self openGLContext] makeCurrentContext];
    g_lab.stop_recording();
    g_lab.disconnect_hardware();
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplOSX_Shutdown();
    ImGui::DestroyContext();
}

@end

@interface ShrikeAppDelegate : NSObject <NSApplicationDelegate>
@property (nonatomic, strong) NSWindow* window;
@property (nonatomic, strong) ShrikeOpenGLView* glView;
@end

@implementation ShrikeAppDelegate

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)sender {
    (void)sender;
    return YES;
}

- (void)applicationWillTerminate:(NSNotification*)notification {
    (void)notification;
    if (self.glView) {
        [self.glView shutdownEngine];
    }
}

- (void)setupMainMenu {
    NSMenu* bar = [[NSMenu alloc] init];
    NSMenuItem* appItem = [[NSMenuItem alloc] init];
    NSMenu* appMenu = [[NSMenu alloc] initWithTitle:@"ShrikeFly Control"];
    NSMenuItem* quitItem = [appMenu addItemWithTitle:@"Quit ShrikeFly Control"
                                              action:@selector(terminate:)
                                       keyEquivalent:@"q"];
    [quitItem setKeyEquivalentModifierMask:NSEventModifierFlagCommand];
    [appItem setSubmenu:appMenu];
    [bar addItem:appItem];
    [NSApp setMainMenu:bar];
}

- (void)applicationDidFinishLaunching:(NSNotification*)notification {
    (void)notification;
    [self setupMainMenu];

    NSRect frame = NSMakeRect(60.0, 60.0, 1520.0, 900.0);
    NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                              NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
    self.window = [[NSWindow alloc] initWithContentRect:frame
                                              styleMask:style
                                                backing:NSBackingStoreBuffered
                                                  defer:YES];
    [self.window setTitle:@"ShrikeFly C++ Control Center — ESP32-S3 SNN"];
    [self.window setAppearance:[NSAppearance appearanceNamed:NSAppearanceNameDarkAqua]];
    [self.window setAcceptsMouseMovedEvents:YES];
    [self.window setOpaque:YES];

    NSOpenGLPixelFormatAttribute attrs[] = {
        NSOpenGLPFAOpenGLProfile, NSOpenGLProfileVersion3_2Core,
        NSOpenGLPFADoubleBuffer,
        NSOpenGLPFAAccelerated,
        NSOpenGLPFAColorSize, 24,
        NSOpenGLPFAAlphaSize, 8,
        NSOpenGLPFADepthSize, 24,
        0
    };
    NSOpenGLPixelFormat* fmt = [[NSOpenGLPixelFormat alloc] initWithAttributes:attrs];
    self.glView = [[ShrikeOpenGLView alloc] initWithFrame:[[self.window contentView] bounds] pixelFormat:fmt];
    [self.glView setWantsBestResolutionOpenGLSurface:YES];
    [self.window setContentView:self.glView];
    [self.window makeFirstResponder:self.glView];
    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
}

@end

int main(int argc, const char* argv[]) {
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--root" && i + 1 < argc) {
            g_opts.root_dir = argv[++i];
        } else if (arg == "--port" && i + 1 < argc) {
            g_opts.port = argv[++i];
        } else if (arg == "--replay" && i + 1 < argc) {
            g_opts.replay_path = argv[++i];
        } else if (arg == "--screenshot" && i + 1 < argc) {
            g_opts.screenshot_path = argv[++i];
        } else if (arg == "--frames" && i + 1 < argc) {
            g_opts.screenshot_frames = std::max(5, std::atoi(argv[++i]));
        } else if (arg == "--trigger-predator" && i + 1 < argc) {
            g_opts.trigger_predator_frame = std::atoi(argv[++i]);
        } else if (arg == "--trigger-stroke" && i + 1 < argc) {
            g_opts.trigger_stroke_frame = std::atoi(argv[++i]);
        }
    }
    g_opts.root_dir = resolve_project_root(g_opts.root_dir);

    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        ShrikeAppDelegate* delegate = [[ShrikeAppDelegate alloc] init];
        [NSApp setDelegate:delegate];
        [NSApp run];
    }
    return 0;
}
