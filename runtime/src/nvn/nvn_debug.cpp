// Debug readback of any NVN texture (docs/NVN.md): NX_DUMP_TEXTURES=<hex NVNtexture*>[,...] writes, at every frame
// NX_DUMP_FRAMES dumps, each listed texture's level 0 / layer 0 to <data root>/frames/NNNNN_<texture>.ppm. The image
// is blitted to RGBA8 first, so float and packed formats come out as the GPU would display them (clamped to 0..1).
// Runs under the GPU lock, after the frame's work completed, on its own command buffer.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "nvn_vk.h"
#include "platform.h"

namespace nx::nvn {

using namespace vk;

VkQueue vk_queue();
uint32_t vk_queue_family();

namespace {

std::vector<uint64_t> dump_list() {
    std::vector<uint64_t> v;
    const char* e = std::getenv("NX_DUMP_TEXTURES");
    while (e && *e) {
        char* end = nullptr;
        uint64_t t = std::strtoull(e, &end, 16);
        if (end == e) break;
        v.push_back(t);
        e = *end == ',' ? end + 1 : end;
    }
    return v;
}

struct Scratch {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory image_memory = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory buffer_memory = VK_NULL_HANDLE;
    void destroy(VkDevice d) {
        if (image) p_vkDestroyImage(d, image, nullptr);
        if (image_memory) p_vkFreeMemory(d, image_memory, nullptr);
        if (buffer) p_vkDestroyBuffer(d, buffer, nullptr);
        if (buffer_memory) p_vkFreeMemory(d, buffer_memory, nullptr);
    }
};

bool make_scratch(Scratch& s, uint32_t w, uint32_t h) {
    VkDevice d = vk_device();
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent = {w, h, 1};
    ii.mipLevels = ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (p_vkCreateImage(d, &ii, nullptr, &s.image) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    p_vkGetImageMemoryRequirements(d, s.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (p_vkAllocateMemory(d, &ai, nullptr, &s.image_memory) != VK_SUCCESS) return false;
    p_vkBindImageMemory(d, s.image, s.image_memory, 0);
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = uint64_t(w) * h * 4;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (p_vkCreateBuffer(d, &bi, nullptr, &s.buffer) != VK_SUCCESS) return false;
    p_vkGetBufferMemoryRequirements(d, s.buffer, &req);
    ai.allocationSize = req.size;
    ai.memoryTypeIndex =
        memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (p_vkAllocateMemory(d, &ai, nullptr, &s.buffer_memory) != VK_SUCCESS) return false;
    p_vkBindBufferMemory(d, s.buffer, s.buffer_memory, 0);
    return true;
}

void write_ppm(const Scratch& s, uint32_t w, uint32_t h, uint64_t frame, uint64_t texture) {
    void* p = nullptr;
    if (p_vkMapMemory(vk_device(), s.buffer_memory, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) return;
    std::string dir = plat::data_root() + "/frames";
    plat::make_dirs(dir);
    char name[64];
    std::snprintf(name, sizeof name, "/%05llu_%llx.ppm", (unsigned long long)frame, (unsigned long long)texture);
    if (FILE* f = plat::fopen_utf8(dir + name, "wb")) {
        std::fprintf(f, "P6\n%u %u\n255\n", w, h);
        const uint8_t* px = static_cast<const uint8_t*>(p);
        for (size_t k = 0; k < size_t(w) * h; k++) std::fwrite(px + k * 4, 1, 3, f);
        std::fclose(f);
    }
    p_vkUnmapMemory(vk_device(), s.buffer_memory);
}

}  // namespace

std::vector<uint64_t> g_dump_extra;  // this submit's (NX_DUMP_ON_FS)
void debug_dump_add(uint64_t texture) {
    if (texture && std::find(g_dump_extra.begin(), g_dump_extra.end(), texture) == g_dump_extra.end())
        g_dump_extra.push_back(texture);
}

void debug_dump_textures(uint64_t frame) {
    static const std::vector<uint64_t> fixed = dump_list();
    std::vector<uint64_t> list = fixed;
    list.insert(list.end(), g_dump_extra.begin(), g_dump_extra.end());
    g_dump_extra.clear();
    if (list.empty()) return;
    VkDevice d = vk_device();
    static VkCommandPool pool = VK_NULL_HANDLE;
    static VkCommandBuffer cb = VK_NULL_HANDLE;
    static VkFence fence = VK_NULL_HANDLE;
    if (!pool) {
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pi.queueFamilyIndex = vk_queue_family();
        p_vkCreateCommandPool(d, &pi, nullptr, &pool);
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        p_vkAllocateCommandBuffers(d, &ai, &cb);
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        p_vkCreateFence(d, &fi, nullptr, &fence);
    }
    for (uint64_t texture : list) {
        GpuImage* src = image_of(texture);
        log("nvn: dump %llx at %llu: %s", (unsigned long long)texture, (unsigned long long)frame,
            !src ? "no image" : src->layout == VK_IMAGE_LAYOUT_UNDEFINED ? "undefined" : "ok");
        if (!src || !src->image || src->layout == VK_IMAGE_LAYOUT_UNDEFINED || !(src->aspect & VK_IMAGE_ASPECT_COLOR_BIT))
            continue;
        uint32_t w = src->width, h = src->height;
        Scratch s;
        if (!make_scratch(s, w, h)) {
            s.destroy(d);
            continue;
        }
        p_vkResetCommandBuffer(cb, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        p_vkBeginCommandBuffer(cb, &bi);
        VkImageLayout back = src->layout;
        transition(cb, *src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        GpuImage dst;
        dst.image = s.image;
        dst.format = VK_FORMAT_R8G8B8A8_UNORM;
        transition(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        if (std::getenv("NX_DUMP_RAW")) {  // 4-byte texels as stored, to <frame>_<texture>.raw (w, h, vk format, data)
            transition(cb, *src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {w, h, 1};
            p_vkCmdCopyImageToBuffer(cb, src->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s.buffer, 1, &r);
            transition(cb, *src, back);
            p_vkEndCommandBuffer(cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cb;
            p_vkResetFences(d, 1, &fence);
            void* p = nullptr;
            if (p_vkQueueSubmit(vk_queue(), 1, &si, fence) == VK_SUCCESS &&
                p_vkWaitForFences(d, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS &&
                p_vkMapMemory(d, s.buffer_memory, 0, VK_WHOLE_SIZE, 0, &p) == VK_SUCCESS) {
                char name[64];
                std::snprintf(name, sizeof name, "/frames/%05llu_%llx.raw", (unsigned long long)frame,
                              (unsigned long long)texture);
                if (FILE* f = plat::fopen_utf8(plat::data_root() + name, "wb")) {
                    uint32_t head[3] = {w, h, uint32_t(src->format)};
                    std::fwrite(head, 4, 3, f);
                    std::fwrite(p, 4, size_t(w) * h, f);
                    std::fclose(f);
                }
                p_vkUnmapMemory(d, s.buffer_memory);
            }
            s.destroy(d);
            continue;
        }
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1] = {int32_t(w), int32_t(h), 1};
        blit.dstSubresource = blit.srcSubresource;
        blit.dstOffsets[1] = blit.srcOffsets[1];
        p_vkCmdBlitImage(cb, src->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s.image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
        transition(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {w, h, 1};
        p_vkCmdCopyImageToBuffer(cb, s.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s.buffer, 1, &r);
        transition(cb, *src, back);
        p_vkEndCommandBuffer(cb);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        p_vkResetFences(d, 1, &fence);
        if (p_vkQueueSubmit(vk_queue(), 1, &si, fence) == VK_SUCCESS) {
            p_vkWaitForFences(d, 1, &fence, VK_TRUE, UINT64_MAX);
            write_ppm(s, w, h, frame, texture);
        }
        s.destroy(d);
    }
}

// NX_DUMP_ON_TARGET / NX_DUMP_ON_FS (nvn_draw.cpp): the n-th requesting draw of a submit, every NX_DUMP_TARGET_EVERY-th
// (default NX_DUMP_FRAMES) is read back when the submit completes.
void debug_dump_requested(uint64_t n) {
    static const uint64_t every = [] {
        const char* e = std::getenv("NX_DUMP_TARGET_EVERY");
        return e ? std::strtoull(e, nullptr, 10) : uint64_t(frame_dump_every());
    }();
    if (n && every && n % every == 0) debug_dump_textures(n);
}

// ---- presented frames (NX_DUMP_FRAMES=N) ----------------------------------------------------------------------------
// Every Nth presented texture is read back and written to <data root>/frames/NNNNN.ppm (what the game drew,
// independent of the window). The copy is recorded into the present's command buffer, written after its fence.

uint32_t frame_dump_every() {
    static uint32_t n = [] {
        const char* e = std::getenv("NX_DUMP_FRAMES");
        return e ? uint32_t(std::strtoul(e, nullptr, 10)) : 0u;
    }();
    return n;
}

// NX_DUMP_FRAMES, or on demand while playing: a file named dump_frames in the data folder (optionally holding
// "<count> [<every>]", default 40 frames, every 2nd) dumps the next presented frames, then is deleted. The game runs
// at full speed until then, for glitches that only show in a long session (DEBUG-2 #77). Checked once a second.
bool frame_dump_due(uint64_t presents) {
    static uint64_t left = 0, every = 2, next_check = 0;
    static const bool log_on = [] {
        if (std::getenv("NX_LOG")) return true;
        const char* en = std::getenv("NX_ENABLE_LOG");
        if (en && en[0] == '1') return true;
        const char* btn = std::getenv("NX_DEBUG_TRACE_BTN");
        return btn && btn[0] == '1';
    }();
    if ((plat::kDiagnostics || log_on) && presents >= next_check) {
        next_check = presents + 60;
        std::string path = plat::data_root() + "/dump_frames";
        if (FILE* f = plat::fopen_utf8(path, "rb")) {
            unsigned long long n = 40, e = 2;
            int got = std::fscanf(f, "%llu %llu", &n, &e);
            std::fclose(f);
            std::remove(path.c_str());
            left = got >= 1 && n ? n : 40, every = got >= 2 && e ? e : 2;
            log("dump_frames: the next %llu frames, every %llu (from present %llu)", (unsigned long long)left,
                (unsigned long long)every, (unsigned long long)presents);
        }
    }
    if (left && presents % every == 0) return left--, true;
    // NX_DUMP_EVERY_S=<seconds> (study fps-unlock-1710): a dump every <seconds> of wall time since the first present, so
    // runs at different frame rates are compared at equal wall times. The wall time is logged with the present number.
    static const double every_s = std::getenv("NX_DUMP_EVERY_S") ? std::atof(std::getenv("NX_DUMP_EVERY_S")) : 0.0;
    if (every_s > 0) {
        static uint64_t t0 = 0, next_ns = 0, last_presents = ~0ull;
        static bool last_due = false;
        if (presents == last_presents) return last_due;
        last_presents = presents;
        uint64_t now = plat::monotonic_ns();
        if (!t0) t0 = now, next_ns = now + uint64_t(every_s * 1e9);
        last_due = now >= next_ns;
        if (last_due) {
            next_ns += uint64_t(every_s * 1e9);
            log("dump_frames: present %llu at %.2f s wall", (unsigned long long)presents, double(now - t0) / 1e9);
        }
        return last_due;
    }
    return frame_dump_every() && presents % frame_dump_every() == 0;
}

namespace {

struct Readback {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint64_t size = 0;
};

Readback g_readback;

}  // namespace

bool frame_dump_record(VkCommandBuffer cb, GpuImage& img) {
    VkDevice d = vk_device();
    uint64_t size = uint64_t(img.width) * img.height * 4;
    if (img.format != VK_FORMAT_R8G8B8A8_UNORM && img.format != VK_FORMAT_R8G8B8A8_SRGB &&
        img.format != VK_FORMAT_B8G8R8A8_UNORM)
        return false;
    if (g_readback.size < size) {
        if (g_readback.buffer) p_vkDestroyBuffer(d, g_readback.buffer, nullptr);
        if (g_readback.memory) p_vkFreeMemory(d, g_readback.memory, nullptr);
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = size;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        p_vkCreateBuffer(d, &bi, nullptr, &g_readback.buffer);
        VkMemoryRequirements req{};
        p_vkGetBufferMemoryRequirements(d, g_readback.buffer, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex =
            memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        p_vkAllocateMemory(d, &ai, nullptr, &g_readback.memory);
        p_vkBindBufferMemory(d, g_readback.buffer, g_readback.memory, 0);
        g_readback.size = size;
    }
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {img.width, img.height, 1};
    p_vkCmdCopyImageToBuffer(cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_readback.buffer, 1, &r);
    return true;
}

void frame_dump_write(const GpuImage& img, uint64_t frame) {
    void* p = nullptr;
    if (p_vkMapMemory(vk_device(), g_readback.memory, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) return;
    std::string dir = plat::data_root() + "/frames";
    plat::make_dirs(dir);
    char name[64];
    std::snprintf(name, sizeof name, "/%05llu.ppm", (unsigned long long)frame);
    if (FILE* f = plat::fopen_utf8(dir + name, "wb")) {
        std::fprintf(f, "P6\n%u %u\n255\n", img.width, img.height);
        const uint8_t* px = static_cast<const uint8_t*>(p);
        bool bgra = img.format == VK_FORMAT_B8G8R8A8_UNORM;
        std::vector<uint8_t> row(size_t(img.width) * 3);
        for (uint32_t y = 0; y < img.height; y++) {
            for (uint32_t x = 0; x < img.width; x++) {
                const uint8_t* s = px + (size_t(y) * img.width + x) * 4;
                row[x * 3 + 0] = bgra ? s[2] : s[0];
                row[x * 3 + 1] = s[1];
                row[x * 3 + 2] = bgra ? s[0] : s[2];
            }
            std::fwrite(row.data(), 1, row.size(), f);
        }
        std::fclose(f);
    }
    p_vkUnmapMemory(vk_device(), g_readback.memory);
}

// ---- GPU profile (NX_GPU_PROFILE=1) --------------------------------------------------------------------------------
// A timestamp at the start of every render pass and at the end of each submit; the time between two marks goes to
// the first one's label ("<target WxH> fs <hash>"). Totals per label are logged every 60 presents, largest first.
// Apple GPUs sample timestamps at encoder boundaries, which is what render passes are here.

namespace {

constexpr uint32_t kMarks = 1024;
VkQueryPool g_queries = VK_NULL_HANDLE;
std::vector<std::string> g_labels;
// Per label: ms, passes, and what the replay recorded in them (draws, vertices, pipeline binds, set binds).
struct Counts {
    uint64_t c[4] = {};
};
struct Total {
    double ms = 0;
    uint64_t passes = 0;
    Counts n;
};
std::map<std::string, Total> g_totals;
Counts g_counts;                     // running, from gpu_profile_count
std::vector<Counts> g_mark_counts;  // g_counts at each mark
double g_period_ns = 1.0;

}  // namespace

void gpu_profile_begin(VkCommandBuffer cb) {
    if (!gpu_profile_on()) return;
    if (!g_queries) {
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = kMarks;
        p_vkCreateQueryPool(vk_device(), &qi, nullptr, &g_queries);
        VkPhysicalDeviceProperties props{};
        p_vkGetPhysicalDeviceProperties(vk_physical(), &props);
        g_period_ns = props.limits.timestampPeriod;
    }
    p_vkCmdResetQueryPool(cb, g_queries, 0, kMarks);
    g_labels.clear(), g_mark_counts.clear();
}

void gpu_profile_count(int what, uint64_t n) {
    if (!gpu_profile_on()) return;
    if (what == 0) g_counts.c[0]++, g_counts.c[1] += n;  // a draw and its vertices
    else if (what == 1 || what == 2) g_counts.c[what + 1] += n;
}

void gpu_profile_mark(VkCommandBuffer cb, const std::string& label) {
    if (!gpu_profile_on() || !g_queries || g_labels.size() >= kMarks) return;
    p_vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_queries, uint32_t(g_labels.size()));
    g_labels.push_back(label);
    g_mark_counts.push_back(g_counts);
}

void gpu_profile_annotate(const std::string& text) {
    if (gpu_profile_on() && !g_labels.empty()) g_labels.back() += text;
}

void gpu_profile_collect() {  // after the submit's fence
    if (!gpu_profile_on() || g_labels.size() < 2) return;
    std::vector<uint64_t> t(g_labels.size());
    if (p_vkGetQueryPoolResults(vk_device(), g_queries, 0, uint32_t(t.size()), t.size() * 8, t.data(), 8,
                                VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
        return;
    for (size_t k = 0; k + 1 < t.size(); k++) {
        auto& e = g_totals[g_labels[k]];
        e.ms += double(t[k + 1] - t[k]) * g_period_ns / 1e6;
        e.passes++;
        if (k + 1 < g_mark_counts.size())
            for (int j = 0; j < 4; j++) e.n.c[j] += g_mark_counts[k + 1].c[j] - g_mark_counts[k].c[j];
    }
}

void gpu_profile_log(uint64_t frames) {
    if (!gpu_profile_on()) return;
    std::vector<std::pair<double, std::string>> v;
    for (auto& [label, e] : g_totals) v.push_back({e.ms, label});
    std::sort(v.rbegin(), v.rend());
    double total = 0;
    for (auto& e : v) total += e.first;
    log("gpu profile: %8.2f ms/frame in all, %zu labels", total / double(frames), v.size());
    for (size_t k = 0; k < v.size() && k < 40; k++) {
        const Total& e = g_totals[v[k].second];
        const double f = double(frames);
        log("gpu profile: %8.2f ms/frame  %s (%llu passes; per frame %.0f draws, %.1fk vertices, %.0f pipeline binds, "
            "%.0f set binds)",
            v[k].first / f, v[k].second.c_str(), (unsigned long long)e.passes, double(e.n.c[0]) / f,
            double(e.n.c[1]) / f / 1000.0, double(e.n.c[2]) / f, double(e.n.c[3]) / f);
    }
    g_totals.clear();
}

// ---- mid-frame snapshots (NX_SNAP_DRAWS=<draw>,<draw>,...) -------------------------------------------------------
// Right after each listed draw (numbers as NX_TRACE_DRAWS prints them), colour target 0 is blitted to RGBA8 in the
// same command buffer; after the submit each copy is written to frames/snap_<draw>.ppm. Shows a frame being built.

namespace {

struct Snap {
    Scratch s;
    VkBuffer native_buffer = VK_NULL_HANDLE;
    VkDeviceMemory native_memory = VK_NULL_HANDLE;
    uint32_t w = 0, h = 0;
    uint64_t draw = 0;
    uint32_t raw_format = 0;  // NX_SNAP_RAW: the texels as stored (4-byte formats), written as .raw
    bool probe = false;
    char stage[512] = {};
    uint64_t texture = 0;
    uint32_t source_format = 0, level = 0, layer = 0;
    uint32_t source_w = 0, source_h = 0;
    uint32_t source_x = 0, source_y = 0;
    uint64_t pass = 0, frame = 0;
    uint32_t source_mrt = UINT32_MAX, output_target = UINT32_MAX;
};
std::vector<Snap> g_snaps;
struct DepthStencilSnap {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint32_t w = 0, h = 0, x = 0, y = 0, level = 0, layer = 0;
    uint64_t draw = 0, pass = 0, frame = 0, texture = 0;
    char stage[32] = {};
};
std::vector<DepthStencilSnap> g_depth_stencil_snaps;
VkQueryPool g_probe_coverage_pool = VK_NULL_HANDLE;
bool g_probe_coverage_precise = false;
bool g_probe_coverage_recorded = false, g_probe_coverage_ended = false;
uint64_t g_probe_coverage_draw = 0, g_probe_coverage_pass = 0;
std::string g_probe_coverage_vs, g_probe_coverage_fs;

}  // namespace

bool debug_snap_wanted(uint64_t draw) {
    static const std::vector<uint64_t> list = [] {
        std::vector<uint64_t> v;
        const char* e = std::getenv("NX_SNAP_DRAWS");
        while (e && *e) {
            char* end = nullptr;
            uint64_t n = std::strtoull(e, &end, 10);
            if (end == e) break;
            v.push_back(n);
            e = *end == ',' ? end + 1 : end;
        }
        return v;
    }();
    return std::find(list.begin(), list.end(), draw) != list.end();
}

uint32_t g_snap_layer = 0, g_snap_level = 0;  // which layer and level the next debug_snapshot reads (nvn_draw.cpp)

void debug_snapshot(VkCommandBuffer cb, GpuImage& img, uint64_t draw) {
    if (!img.image || !(img.aspect & VK_IMAGE_ASPECT_COLOR_BIT)) return;
    Snap snap;
    snap.w = img.width, snap.h = img.height, snap.draw = draw;
    // NX_SNAP_CROP=x,y,w,h (fractions of the image): only that part (8 MB per whole 1080p snapshot otherwise).
    static float crop[4] = {0, 0, 1, 1};
    static const bool cropped = [] {
        const char* e = std::getenv("NX_SNAP_CROP");
        return e && std::sscanf(e, "%f,%f,%f,%f", &crop[0], &crop[1], &crop[2], &crop[3]) == 4;
    }();
    int32_t x0 = 0, y0 = 0;
    if (cropped) {
        x0 = int32_t(crop[0] * img.width), y0 = int32_t(crop[1] * img.height);
        snap.w = std::max(1u, std::min(uint32_t(crop[2] * img.width), img.width - uint32_t(x0)));
        snap.h = std::max(1u, std::min(uint32_t(crop[3] * img.height), img.height - uint32_t(y0)));
    }
    static const bool raw_early = std::getenv("NX_SNAP_RAW") != nullptr;
    const bool wide = raw_early && img.format == VK_FORMAT_R16G16B16A16_SFLOAT;  // 8-byte texels: a buffer twice as wide
    if (!make_scratch(snap.s, snap.w * (wide ? 2 : 1), snap.h)) {
        snap.s.destroy(vk_device());
        return;
    }
    VkImageLayout back = img.layout;
    transition(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    // NX_SNAP_RAW=1: 4-byte formats (R32F depth copies, RG16F, ...) as stored, to frames/00000_<draw>.raw (u32 width,
    // height, VkFormat, then the texels): an RGBA8 blit rounds small floats to 0..2.
    static const bool raw = std::getenv("NX_SNAP_RAW") != nullptr;
    if (raw && (img.format == VK_FORMAT_R32_SFLOAT || img.format == VK_FORMAT_R16G16_SFLOAT ||
                img.format == VK_FORMAT_R32_UINT || img.format == VK_FORMAT_R8G8B8A8_UNORM || wide)) {
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageOffset = {x0, y0, 0};
        r.imageExtent = {snap.w, snap.h, 1};
        p_vkCmdCopyImageToBuffer(cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, snap.s.buffer, 1, &r);
        if (back != VK_IMAGE_LAYOUT_UNDEFINED) transition(cb, img, back);
        snap.raw_format = uint32_t(img.format);
        g_snaps.push_back(snap);
        return;
    }
    GpuImage dst;
    dst.image = snap.s.image;
    dst.format = VK_FORMAT_R8G8B8A8_UNORM;
    transition(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, std::min(g_snap_level, img.levels - 1), std::min(g_snap_layer, img.layers - 1), 1};
    blit.srcOffsets[0] = {x0, y0, 0};
    blit.srcOffsets[1] = {x0 + int32_t(snap.w), y0 + int32_t(snap.h), 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[1] = {int32_t(snap.w), int32_t(snap.h), 1};
    p_vkCmdBlitImage(cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, snap.s.image,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
    transition(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {snap.w, snap.h, 1};
    p_vkCmdCopyImageToBuffer(cb, snap.s.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, snap.s.buffer, 1, &r);
    if (back != VK_IMAGE_LAYOUT_UNDEFINED) transition(cb, img, back);
    g_snaps.push_back(snap);
}

// Targeted attachment probe. Like NX_SNAP_DRAWS, this records a blit/copy in the active submit and
// consumes it only after that submit's fence; it never waits or maps memory during rendering.
void debug_probe_snapshot(VkCommandBuffer cb, GpuImage& img, uint64_t draw, uint64_t pass, uint64_t frame,
                          const char* stage, uint64_t texture, VkFormat format,
                          uint32_t level, uint32_t layer, uint32_t source_mrt,
                          uint32_t output_target) {
    if (!img.image || !(img.aspect & VK_IMAGE_ASPECT_COLOR_BIT) || level >= img.levels || layer >= img.layers) return;
    VkFormatProperties src_props{}, dst_props{};
    p_vkGetPhysicalDeviceFormatProperties(vk_physical(), img.format, &src_props);
    p_vkGetPhysicalDeviceFormatProperties(vk_physical(), VK_FORMAT_R8G8B8A8_UNORM, &dst_props);
    if (!(src_props.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) ||
        !(dst_props.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT)) {
        log("attachment probe: skip %s draw %llu tex %llx vkfmt %d: blit unsupported (src features 0x%x, dst 0x%x)",
            stage ? stage : "capture", (unsigned long long)draw, (unsigned long long)texture, int(img.format),
            src_props.optimalTilingFeatures, dst_props.optimalTilingFeatures);
        return;
    }
    const uint32_t mip_w = std::max(1u, img.width >> level), mip_h = std::max(1u, img.height >> level);
    struct Region { bool set = false; uint32_t x = 0, y = 0, w = 64, h = 64; };
    static const Region region = [] {
        Region r;
        const char* e = std::getenv("NX_TRACE_ATTACHMENT_REGION");
        if (!e) return r;
        uint64_t v[4]{};
        for (uint32_t k = 0; k < 4; ++k) {
            char* end = nullptr;
            v[k] = std::strtoull(e, &end, 10);
            if (end == e || v[k] > UINT32_MAX || (k < 3 && *end != ',')) return r;
            e = k < 3 ? end + 1 : end;
        }
        if (*e || !v[2] || !v[3]) return r;
        r.set = true;
        r.x = uint32_t(v[0]), r.y = uint32_t(v[1]);
        r.w = std::min(uint32_t(v[2]), 256u), r.h = std::min(uint32_t(v[3]), 256u);
        return r;
    }();
    const uint32_t w = std::min(region.w, mip_w), h = std::min(region.h, mip_h);
    const uint32_t x = region.set ? std::min(region.x, mip_w - w) : (mip_w - w) / 2;
    const uint32_t y = region.set ? std::min(region.y, mip_h - h) : (mip_h - h) / 2;
    Snap snap;
    snap.w = w, snap.h = h, snap.draw = draw, snap.pass = pass, snap.frame = frame, snap.probe = true;
    snap.texture = texture, snap.source_format = uint32_t(format), snap.level = level, snap.layer = layer;
    snap.source_mrt = source_mrt, snap.output_target = output_target;
    snap.source_w = mip_w, snap.source_h = mip_h;
    snap.source_x = x, snap.source_y = y;
    std::snprintf(snap.stage, sizeof snap.stage, "%s", stage ? stage : "capture");
    if (!make_scratch(snap.s, w, h)) { snap.s.destroy(vk_device()); return; }
    const VkImageLayout back = img.layout;
    transition(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    GpuImage dst;
    dst.image = snap.s.image;
    dst.format = VK_FORMAT_R8G8B8A8_UNORM;
    transition(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1};
    blit.srcOffsets[0] = {int32_t(x), int32_t(y), 0};
    blit.srcOffsets[1] = {int32_t(x + w), int32_t(y + h), 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[1] = {int32_t(w), int32_t(h), 1};
    p_vkCmdBlitImage(cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, snap.s.image,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
    transition(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {w, h, 1};
    p_vkCmdCopyImageToBuffer(cb, snap.s.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, snap.s.buffer, 1, &copy);
    if (img.format == VK_FORMAT_R32_SFLOAT || img.format == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = uint64_t(w) * h * 4;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkDevice d = vk_device();
        if (p_vkCreateBuffer(d, &bi, nullptr, &snap.native_buffer) == VK_SUCCESS) {
            VkMemoryRequirements req{};
            p_vkGetBufferMemoryRequirements(d, snap.native_buffer, &req);
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            if (p_vkAllocateMemory(d, &ai, nullptr, &snap.native_memory) == VK_SUCCESS) {
                p_vkBindBufferMemory(d, snap.native_buffer, snap.native_memory, 0);
                VkBufferImageCopy native{};
                native.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1};
                native.imageOffset = {int32_t(x), int32_t(y), 0};
                native.imageExtent = {w, h, 1};
                p_vkCmdCopyImageToBuffer(cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, snap.native_buffer, 1, &native);
            } else {
                p_vkDestroyBuffer(d, snap.native_buffer, nullptr);
                snap.native_buffer = VK_NULL_HANDLE;
            }
        }
    }
    if (back != VK_IMAGE_LAYOUT_UNDEFINED) transition(cb, img, back);
    g_snaps.push_back(snap);
}

void debug_probe_depth_stencil(VkCommandBuffer cb, GpuImage& img, uint64_t draw, uint64_t pass,
                               uint64_t frame, const char* stage, uint64_t texture,
                               uint32_t level, uint32_t layer) {
    const bool has_depth = (img.aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
    const bool has_stencil = (img.aspect & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
    if (!img.image || !has_depth || !has_stencil) {
        log("attachment probe: skip depth/stencil capture stage=%s draw=%llu texture=%llx image=%p format=%d aspect=0x%x depth=%u stencil=%u extent=%ux%u levels=%u layers=%u",
            stage ? stage : "ds", (unsigned long long)draw, (unsigned long long)texture,
            (void*)img.image, int(img.format), img.aspect, has_depth, has_stencil,
            img.width, img.height, img.levels, img.layers);
        return;
    }
    // The readback layout below is specifically D32_SFLOAT_S8_UINT: 4 bytes of depth
    // followed by a separate 1-byte stencil aspect per texel.
    if (img.format != VK_FORMAT_D32_SFLOAT_S8_UINT) {
        log("attachment probe: skip depth/stencil capture stage=%s draw=%llu texture=%llx: unsupported VkFormat=%d (expected D32_SFLOAT_S8_UINT)",
            stage ? stage : "ds", (unsigned long long)draw, (unsigned long long)texture, int(img.format));
        return;
    }
    if (level >= img.levels || layer >= img.layers) {
        log("attachment probe: skip depth/stencil capture stage=%s draw=%llu: invalid view level=%u layer=%u (image %u levels, %u layers)",
            stage ? stage : "ds", (unsigned long long)draw, level, layer, img.levels, img.layers);
        return;
    }
    const uint32_t mip_w = std::max(1u, img.width >> level);
    const uint32_t mip_h = std::max(1u, img.height >> level);
    struct Region { bool set = false; uint32_t x = 0, y = 0, w = 256, h = 256; };
    static const Region region = [] {
        Region r;
        const char* e = std::getenv("NX_TRACE_ATTACHMENT_REGION");
        if (!e) return r;
        uint64_t v[4]{};
        for (uint32_t k = 0; k < 4; ++k) {
            char* end = nullptr;
            v[k] = std::strtoull(e, &end, 10);
            if (end == e || v[k] > UINT32_MAX || (k < 3 && *end != ',')) return r;
            e = k < 3 ? end + 1 : end;
        }
        if (*e || !v[2] || !v[3]) return r;
        r.set = true;
        r.x = uint32_t(v[0]), r.y = uint32_t(v[1]);
        r.w = std::min(uint32_t(v[2]), 256u), r.h = std::min(uint32_t(v[3]), 256u);
        return r;
    }();
    const uint32_t w = std::min(mip_w, region.w), h = std::min(mip_h, region.h);
    if (!w || !h) {
        log("attachment probe: skip depth/stencil capture stage=%s draw=%llu: zero-sized image %ux%u",
            stage ? stage : "ds", (unsigned long long)draw, img.width, img.height);
        return;
    }
    const uint32_t x = region.set ? std::min(region.x, mip_w - w) : std::min(512u, mip_w - w);
    const uint32_t y = region.set ? std::min(region.y, mip_h - h) : std::min(256u, mip_h - h);
    DepthStencilSnap snap;
    snap.w = w; snap.h = h; snap.x = x; snap.y = y; snap.level = level; snap.layer = layer;
    snap.draw = draw; snap.pass = pass; snap.frame = frame; snap.texture = texture;
    std::snprintf(snap.stage, sizeof snap.stage, "%s", stage ? stage : "ds");
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = uint64_t(w) * h * 8;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkDevice d = vk_device();
    if (p_vkCreateBuffer(d, &bi, nullptr, &snap.buffer) != VK_SUCCESS) {
        log("attachment probe: depth/stencil capture stage=%s draw=%llu: vkCreateBuffer failed",
            snap.stage, (unsigned long long)draw);
        return;
    }
    VkMemoryRequirements req{};
    p_vkGetBufferMemoryRequirements(d, snap.buffer, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (p_vkAllocateMemory(d, &ai, nullptr, &snap.memory) != VK_SUCCESS ||
        p_vkBindBufferMemory(d, snap.buffer, snap.memory, 0) != VK_SUCCESS) {
        if (snap.memory) p_vkFreeMemory(d, snap.memory, nullptr);
        p_vkDestroyBuffer(d, snap.buffer, nullptr);
        log("attachment probe: depth/stencil capture stage=%s draw=%llu: host-visible buffer allocation/bind failed",
            snap.stage, (unsigned long long)draw);
        return;
    }
    const VkImageLayout back = img.layout;
    transition(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy copies[2]{};
    copies[0].bufferOffset = 0;
    copies[0].imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, level, layer, 1};
    copies[0].imageOffset = {int32_t(x), int32_t(y), 0};
    copies[0].imageExtent = {w, h, 1};
    copies[1] = copies[0];
    copies[1].bufferOffset = uint64_t(w) * h * 4;
    copies[1].imageSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
    p_vkCmdCopyImageToBuffer(cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, snap.buffer, 2, copies);
    if (back != VK_IMAGE_LAYOUT_UNDEFINED) transition(cb, img, back);
    log("attachment probe: depth-stencil capture stage=%s draw=%llu pass=%llu frame=%llu texture=%llx VkFormat=%d aspect=0x%x mip=%u layer=%u extent=%ux%u region=%u,%u %ux%u layoutBefore=%d layoutAfter=%d depthOffset=0 stencilOffset=%llu bytesPerAspectTexel=4,1",
        snap.stage, (unsigned long long)draw, (unsigned long long)pass, (unsigned long long)frame,
        (unsigned long long)texture, int(img.format), img.aspect, level, layer, mip_w, mip_h,
        x, y, w, h, int(back), int(back), (unsigned long long)(uint64_t(w) * h * 4));
    g_depth_stencil_snaps.push_back(snap);
}

void debug_probe_coverage_begin_submit(VkCommandBuffer cb) {
    g_probe_coverage_recorded = g_probe_coverage_ended = false;
    static const bool on = std::getenv("NX_TRACE_ATTACHMENTS") || std::getenv("NX_TRACE_ATTACHMENT_SHADERS");
    if (!on) return;
    if (!g_probe_coverage_pool) {
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_OCCLUSION;
        qi.queryCount = 1;
        g_probe_coverage_precise = vk_features().occlusionQueryPrecise == VK_TRUE;
        const VkResult result = p_vkCreateQueryPool(vk_device(), &qi, nullptr, &g_probe_coverage_pool);
        if (result != VK_SUCCESS) {
            g_probe_coverage_pool = VK_NULL_HANDLE;
            return;
        }
    }
    p_vkCmdResetQueryPool(cb, g_probe_coverage_pool, 0, 1);
}

bool debug_probe_coverage_begin(VkCommandBuffer cb, uint64_t draw, uint64_t pass,
                                const char* vs, const char* fs) {
    if (!g_probe_coverage_pool || g_probe_coverage_recorded) return false;
    p_vkCmdBeginQuery(cb, g_probe_coverage_pool, 0,
                      g_probe_coverage_precise ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
    g_probe_coverage_recorded = true;
    g_probe_coverage_ended = false;
    g_probe_coverage_draw = draw, g_probe_coverage_pass = pass;
    g_probe_coverage_vs = vs ? vs : "-", g_probe_coverage_fs = fs ? fs : "-";
    log("attachment probe: coverage query begin draw=%llu pass=%llu VS=%s FS=%s preciseSupported=%u mode=%s (occlusion samples passing raster/depth/stencil)",
        (unsigned long long)draw, (unsigned long long)pass,
        g_probe_coverage_vs.c_str(), g_probe_coverage_fs.c_str(), g_probe_coverage_precise,
        g_probe_coverage_precise ? "precise-count" : "boolean-nonzero-only");
    return true;
}

void debug_probe_coverage_end(VkCommandBuffer cb) {
    if (!g_probe_coverage_recorded || g_probe_coverage_ended) return;
    p_vkCmdEndQuery(cb, g_probe_coverage_pool, 0);
    g_probe_coverage_ended = true;
}

bool debug_snapshots_pending() {
    return !g_snaps.empty() || !g_depth_stencil_snaps.empty() || (g_probe_coverage_recorded && g_probe_coverage_ended);
}

void debug_snapshots_write() {  // after the submit's fence
    if (g_probe_coverage_recorded && g_probe_coverage_ended) {
        uint64_t samples = 0;
        const VkResult result = p_vkGetQueryPoolResults(vk_device(), g_probe_coverage_pool, 0, 1,
            sizeof(samples), &samples, sizeof(samples), VK_QUERY_RESULT_64_BIT);
        if (result == VK_SUCCESS)
            log("attachment probe: coverage query result draw=%llu pass=%llu VS=%s FS=%s mode=%s samplesPassed=%llu",
                (unsigned long long)g_probe_coverage_draw, (unsigned long long)g_probe_coverage_pass,
                g_probe_coverage_vs.c_str(), g_probe_coverage_fs.c_str(),
                g_probe_coverage_precise ? "precise-count" : "boolean-nonzero-only", (unsigned long long)samples);
        else
            log("attachment probe: coverage query result unavailable draw=%llu pass=%llu VkResult=%d",
                (unsigned long long)g_probe_coverage_draw, (unsigned long long)g_probe_coverage_pass, result);
        g_probe_coverage_recorded = g_probe_coverage_ended = false;
    }
    for (DepthStencilSnap& snap : g_depth_stencil_snaps) {
        void* p = nullptr;
        if (p_vkMapMemory(vk_device(), snap.memory, 0, VK_WHOLE_SIZE, 0, &p) == VK_SUCCESS) {
            const uint64_t pixels = uint64_t(snap.w) * snap.h;
            const float* depth = static_cast<const float*>(p);
            const uint8_t* stencil = static_cast<const uint8_t*>(p) + pixels * 4;
            double sum = 0; float mn = INFINITY, mx = -INFINITY;
            uint64_t bins[10]{}, outside = 0, stencil_counts[256]{};
            for (uint64_t i = 0; i < pixels; ++i) {
                const float v = depth[i];
                if (std::isfinite(v)) { mn = std::min(mn, v); mx = std::max(mx, v); sum += v; if (v < 0 || v > 1) ++outside; else ++bins[std::min(9u, uint32_t(v * 10))]; }
                ++stencil_counts[stencil[i]];
            }
            char path[1024];
            std::string dir = plat::data_root() + "/frames"; plat::make_dirs(dir);
            std::snprintf(path, sizeof path, "%s/probe_f%llu_d%llu_p%llu_t%llx_%s_depth.raw", dir.c_str(),
                (unsigned long long)snap.frame, (unsigned long long)snap.draw, (unsigned long long)snap.pass,
                (unsigned long long)snap.texture, snap.stage);
            if (FILE* f = plat::fopen_utf8(path, "wb")) { uint32_t h[4] = {snap.w,snap.h,uint32_t(VK_FORMAT_D32_SFLOAT_S8_UINT),VK_IMAGE_ASPECT_DEPTH_BIT}; std::fwrite(h,4,4,f); std::fwrite(depth,4,size_t(pixels),f); std::fclose(f); }
            log("attachment probe: depth stats stage=%s draw=%llu pass=%llu frame=%llu region=%u,%u %ux%u min=%g max=%g mean=%g outOf01=%llu bins[0..0.1,...,0.9..1]=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu raw=%s",
                snap.stage,(unsigned long long)snap.draw,(unsigned long long)snap.pass,(unsigned long long)snap.frame,snap.x,snap.y,snap.w,snap.h,
                mn,mx,float(sum/pixels),(unsigned long long)outside,(unsigned long long)bins[0],(unsigned long long)bins[1],(unsigned long long)bins[2],(unsigned long long)bins[3],(unsigned long long)bins[4],(unsigned long long)bins[5],(unsigned long long)bins[6],(unsigned long long)bins[7],(unsigned long long)bins[8],(unsigned long long)bins[9],path);
            std::snprintf(path, sizeof path, "%s/probe_f%llu_d%llu_p%llu_t%llx_%s_stencil.raw", dir.c_str(),
                (unsigned long long)snap.frame, (unsigned long long)snap.draw, (unsigned long long)snap.pass,
                (unsigned long long)snap.texture, snap.stage);
            if (FILE* f = plat::fopen_utf8(path, "wb")) { uint32_t h[4] = {snap.w,snap.h,uint32_t(VK_FORMAT_D32_SFLOAT_S8_UINT),VK_IMAGE_ASPECT_STENCIL_BIT}; std::fwrite(h,4,4,f); std::fwrite(stencil,1,size_t(pixels),f); std::fclose(f); }
            for (unsigned i = 0; i < 256; ++i) if (stencil_counts[i]) log("attachment probe: stencil stats stage=%s draw=%llu value=%u count=%llu",snap.stage,(unsigned long long)snap.draw,i,(unsigned long long)stencil_counts[i]);
            p_vkUnmapMemory(vk_device(), snap.memory);
        }
        p_vkDestroyBuffer(vk_device(), snap.buffer, nullptr);
        p_vkFreeMemory(vk_device(), snap.memory, nullptr);
    }
    g_depth_stencil_snaps.clear();
    for (Snap& snap : g_snaps) {
        void* p = nullptr;
        if (snap.raw_format == VK_FORMAT_R16G16B16A16_SFLOAT &&
            p_vkMapMemory(vk_device(), snap.s.buffer_memory, 0, VK_WHOLE_SIZE, 0, &p) == VK_SUCCESS) {
            // RGBA16F: how many texels hold NaN or Inf (NX_SNAP_RAW + NX_DUMP_DRAW_TEXTURES), and the largest finite value
            const uint16_t* h = static_cast<const uint16_t*>(p);
            uint64_t nan = 0, inf = 0, n = uint64_t(snap.w) * snap.h * 4;
            float big = 0;
            for (uint64_t k = 0; k < n; k++) {
                uint32_t e = h[k] >> 10 & 31, m = h[k] & 1023;
                if (e == 31) (m ? nan : inf)++;
                else big = std::max(big, std::ldexp(float(1024 + m), int(e) - 25) * (e ? 1.0f : 0.0f));
            }
            log("snapshot %llx: %ux%u rgba16f, %llu NaN, %llu Inf of %llu values, largest finite %g", (unsigned long long)snap.draw, snap.w,
                snap.h, (unsigned long long)nan, (unsigned long long)inf, (unsigned long long)n, big);
            p_vkUnmapMemory(vk_device(), snap.s.buffer_memory);
        } else if (snap.raw_format && p_vkMapMemory(vk_device(), snap.s.buffer_memory, 0, VK_WHOLE_SIZE, 0, &p) == VK_SUCCESS) {
            char name[64];
            std::snprintf(name, sizeof name, "/frames/00000_%llx.raw", (unsigned long long)snap.draw);
            if (FILE* f = plat::fopen_utf8(plat::data_root() + name, "wb")) {
                uint32_t head[3] = {snap.w, snap.h, snap.raw_format};
                std::fwrite(head, 4, 3, f);
                std::fwrite(p, 4, size_t(snap.w) * snap.h, f);
                std::fclose(f);
            }
            p_vkUnmapMemory(vk_device(), snap.s.buffer_memory);
        } else if (snap.probe && p_vkMapMemory(vk_device(), snap.s.buffer_memory, 0, VK_WHOLE_SIZE, 0, &p) == VK_SUCCESS) {
            const uint8_t* rgba = static_cast<const uint8_t*>(p);
            uint8_t lo[4] = {255, 255, 255, 255}, hi[4] = {};
            uint64_t nonzero = 0, hash = 1469598103934665603ull;
            const uint64_t pixels = uint64_t(snap.w) * snap.h;
            for (uint64_t i = 0; i < pixels; ++i) {
                bool nz = false;
                for (uint32_t c = 0; c < 4; ++c) {
                    const uint8_t v = rgba[i * 4 + c];
                    lo[c] = std::min(lo[c], v), hi[c] = std::max(hi[c], v), nz |= v != 0;
                    hash = (hash ^ v) * 1099511628211ull;
                }
                nonzero += nz;
            }
            const uint64_t center = (uint64_t(snap.h / 2) * snap.w + snap.w / 2) * 4;
            log("attachment probe: stage=%s producerDraw=%llu capturePass=%llu frame=%llu texture=%llx vkfmt=%u source=%ux%u mip=%u layer=%u region=%u,%u %ux%u RGBA8 min %u,%u,%u,%u max %u,%u,%u,%u nonzero %llu/%llu sample %u,%u,%u,%u hash %016llx",
                snap.stage, (unsigned long long)snap.draw, (unsigned long long)snap.pass,
                (unsigned long long)snap.frame, (unsigned long long)snap.texture, snap.source_format,
                snap.source_w, snap.source_h, snap.level, snap.layer, snap.source_x, snap.source_y, snap.w, snap.h,
                lo[0], lo[1], lo[2], lo[3],
                hi[0], hi[1], hi[2], hi[3],
                (unsigned long long)nonzero, (unsigned long long)pixels, rgba[center], rgba[center + 1],
                rgba[center + 2], rgba[center + 3], (unsigned long long)hash);
            std::string dir = plat::data_root() + "/frames";
            plat::make_dirs(dir);
            char path[1024];
            if (snap.source_mrt == UINT32_MAX)
                std::snprintf(path, sizeof path, "%s/probe_f%llu_d%llu_p%llu_mrtNA_out%u_t%llx_%s.ppm", dir.c_str(),
                    (unsigned long long)snap.frame,
                    (unsigned long long)snap.draw, (unsigned long long)snap.pass,
                    snap.output_target, (unsigned long long)snap.texture, snap.stage);
            else
                std::snprintf(path, sizeof path, "%s/probe_f%llu_d%llu_p%llu_mrt%u_out%u_t%llx_%s.ppm", dir.c_str(),
                    (unsigned long long)snap.frame,
                    (unsigned long long)snap.draw, (unsigned long long)snap.pass, snap.source_mrt,
                    snap.output_target, (unsigned long long)snap.texture, snap.stage);
            if (FILE* f = plat::fopen_utf8(path, "wb")) {
                std::fprintf(f, "P6\n%u %u\n255\n", snap.w, snap.h);
                for (uint64_t i = 0; i < pixels; ++i) std::fwrite(rgba + i * 4, 1, 3, f);
                std::fclose(f);
            } else log("attachment probe: failed to open PPM %s", path);
            log("attachment probe: metadata producerDraw=%llu capturePass=%llu frame=%llu sourceMRT=%s%u outputTarget=%s%u texture=%llx source=%ux%u vkfmt=%u mip=%u layer=%u region=%u,%u %ux%u image=%s",
                (unsigned long long)snap.draw, (unsigned long long)snap.pass, (unsigned long long)snap.frame,
                snap.source_mrt == UINT32_MAX ? "NA/" : "", snap.source_mrt,
                snap.output_target == UINT32_MAX ? "NA/" : "", snap.output_target,
                (unsigned long long)snap.texture, snap.source_w, snap.source_h, snap.source_format,
                snap.level, snap.layer, snap.source_x, snap.source_y, snap.w, snap.h, path);
            p_vkUnmapMemory(vk_device(), snap.s.buffer_memory);
            if (snap.native_memory && p_vkMapMemory(vk_device(), snap.native_memory, 0, VK_WHOLE_SIZE, 0, &p) == VK_SUCCESS) {
                const uint32_t* words = static_cast<const uint32_t*>(p);
                char rawpath[1024];
                if (snap.source_mrt == UINT32_MAX)
                    std::snprintf(rawpath, sizeof rawpath, "%s/probe_f%llu_d%llu_p%llu_mrtNA_out%u_t%llx_%s.raw", dir.c_str(),
                        (unsigned long long)snap.frame,
                        (unsigned long long)snap.draw, (unsigned long long)snap.pass,
                        snap.output_target, (unsigned long long)snap.texture, snap.stage);
                else
                    std::snprintf(rawpath, sizeof rawpath, "%s/probe_f%llu_d%llu_p%llu_mrt%u_out%u_t%llx_%s.raw", dir.c_str(),
                        (unsigned long long)snap.frame,
                        (unsigned long long)snap.draw, (unsigned long long)snap.pass, snap.source_mrt,
                        snap.output_target, (unsigned long long)snap.texture, snap.stage);
                if (FILE* f = plat::fopen_utf8(rawpath, "wb")) {
                    uint32_t header[3] = {snap.w, snap.h, snap.source_format};
                    std::fwrite(header, sizeof(uint32_t), 3, f);
                    std::fwrite(words, sizeof(uint32_t), size_t(pixels), f);
                    std::fclose(f);
                } else log("attachment probe: failed to open RAW %s", rawpath);
                if (snap.source_format == VK_FORMAT_R32_SFLOAT) {
                    const float* values = static_cast<const float*>(p);
                    double sum = 0; float mn = INFINITY, mx = -INFINITY; uint64_t finite = 0, nan = 0, inf = 0;
                    for (uint64_t i = 0; i < pixels; ++i) {
                        float v = values[i];
                        if (std::isnan(v)) ++nan; else if (std::isinf(v)) ++inf;
                        else { mn = std::min(mn, v); mx = std::max(mx, v); sum += v; ++finite; }
                    }
                    log("attachment probe: R32_SFLOAT finite=%llu NaN=%llu Inf=%llu min=%g max=%g mean=%g raw=%s",
                        (unsigned long long)finite, (unsigned long long)nan, (unsigned long long)inf,
                        finite ? mn : 0.0f, finite ? mx : 0.0f, finite ? float(sum / finite) : 0.0f, rawpath);
                } else {
                    const unsigned mantissa[3] = {6,6,5};
                    double sum[3]{}; float mn[3] = {INFINITY,INFINITY,INFINITY}, mx[3] = {-INFINITY,-INFINITY,-INFINITY};
                    uint64_t finite[3]{}, nan[3]{}, inf[3]{};
                    for (uint64_t i = 0; i < pixels; ++i) {
                        unsigned packed = words[i], bits[3] = {packed & 0x7ffu, (packed >> 11) & 0x7ffu, packed >> 22};
                        for (unsigned c = 0; c < 3; ++c) {
                            unsigned e = (bits[c] >> mantissa[c]) & 31u, m = bits[c] & ((1u << mantissa[c]) - 1u);
                            float v = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp(float((1u << mantissa[c]) + m), int(e) - 15 - int(mantissa[c])) : std::ldexp(float(m), -14 - int(mantissa[c]));
                            if (std::isnan(v)) ++nan[c]; else if (std::isinf(v)) ++inf[c];
                            else { mn[c] = std::min(mn[c], v); mx[c] = std::max(mx[c], v); sum[c] += v; ++finite[c]; }
                        }
                    }
                    log("attachment probe: B10G11R11 raw=%s R[min=%g max=%g mean=%g finite=%llu NaN=%llu Inf=%llu] G[min=%g max=%g mean=%g finite=%llu NaN=%llu Inf=%llu] B[min=%g max=%g mean=%g finite=%llu NaN=%llu Inf=%llu]",
                        rawpath, mn[0], mx[0], finite[0] ? float(sum[0]/finite[0]) : 0, (unsigned long long)finite[0], (unsigned long long)nan[0], (unsigned long long)inf[0],
                        mn[1], mx[1], finite[1] ? float(sum[1]/finite[1]) : 0, (unsigned long long)finite[1], (unsigned long long)nan[1], (unsigned long long)inf[1],
                        mn[2], mx[2], finite[2] ? float(sum[2]/finite[2]) : 0, (unsigned long long)finite[2], (unsigned long long)nan[2], (unsigned long long)inf[2]);
                }
                p_vkUnmapMemory(vk_device(), snap.native_memory);
            }
        } else if (!snap.raw_format) {
            write_ppm(snap.s, snap.w, snap.h, 0, snap.draw);  // frames/00000_<draw in hex>.ppm
        }
        if (snap.native_buffer) p_vkDestroyBuffer(vk_device(), snap.native_buffer, nullptr);
        if (snap.native_memory) p_vkFreeMemory(vk_device(), snap.native_memory, nullptr);
        snap.s.destroy(vk_device());
    }
    g_snaps.clear();
}

// ---- draws that produce no pixels (NX_ZERO_DRAWS=1) ------------------------------------------------------------------
// Every draw runs inside an occlusion query; after each submit the samples passed are added up per (vertex, fragment)
// shader pair. Every 300 presents the pairs whose draws never produced a pixel are logged, most drawn first: what the
// scene tries to show and we lose (culled, depth-failed, off screen, or broken vertex data).

namespace {

constexpr uint32_t kZeroQueries = 8192;
VkQueryPool g_zero_pool = VK_NULL_HANDLE;
std::vector<std::string> g_zero_labels;  // this submit's queries
struct ZeroStat {
    uint64_t draws = 0, samples = 0;
};
std::map<std::string, ZeroStat> g_zero_stats;

}  // namespace

void zero_draws_begin_submit(VkCommandBuffer cb) {
    if (!zero_draws_on()) return;
    if (!g_zero_pool) {
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_OCCLUSION;
        qi.queryCount = kZeroQueries;
        p_vkCreateQueryPool(vk_device(), &qi, nullptr, &g_zero_pool);
    }
    p_vkCmdResetQueryPool(cb, g_zero_pool, 0, kZeroQueries);
    g_zero_labels.clear();
}

// Around one draw call (inside the render pass). Returns false when this submit's queries are used up.
bool zero_draws_begin(VkCommandBuffer cb, const std::string& label) {
    if (!zero_draws_on() || !g_zero_pool || g_zero_labels.size() >= kZeroQueries) return false;
    p_vkCmdBeginQuery(cb, g_zero_pool, uint32_t(g_zero_labels.size()), 0);
    g_zero_labels.push_back(label);
    return true;
}

void zero_draws_end(VkCommandBuffer cb) { p_vkCmdEndQuery(cb, g_zero_pool, uint32_t(g_zero_labels.size() - 1)); }

void zero_draws_collect() {  // after the submit's fence
    if (!zero_draws_on() || g_zero_labels.empty()) return;
    std::vector<uint64_t> r(g_zero_labels.size());
    if (p_vkGetQueryPoolResults(vk_device(), g_zero_pool, 0, uint32_t(r.size()), r.size() * 8, r.data(), 8,
                                VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
        return;
    for (size_t k = 0; k < r.size(); k++) {
        ZeroStat& z = g_zero_stats[g_zero_labels[k]];
        z.draws++, z.samples += r[k];
    }
}

void zero_draws_log() {
    if (!zero_draws_on()) return;
    std::vector<std::pair<uint64_t, std::string>> zero;
    for (auto& [label, z] : g_zero_stats)
        if (z.samples == 0) zero.push_back({z.draws, label});
    std::sort(zero.rbegin(), zero.rend());
    log("zero draws: %zu of %zu shader pairs produced no pixel", zero.size(), g_zero_stats.size());
    for (size_t k = 0; k < zero.size() && k < 25; k++)
        log("zero draws: %6llu x %s", (unsigned long long)zero[k].first, zero[k].second.c_str());
    g_zero_stats.clear();
}

}  // namespace nx::nvn

namespace nx::nvn {

namespace {
std::vector<uint64_t> g_hud_textures;
uint64_t g_hud_target_texture = 0;

// Level 0 / layer 0 of `img` into a host buffer: block-compressed images as their blocks, others blitted to RGBA8.
// Under the GPU lock, after the frame's work (debug_hud_dump).
bool read_image(GpuImage& img, std::vector<uint8_t>& out, VkFormat& format) {
    VkDevice d = vk_device();
    const bool blocks = img.format >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && img.format <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK;
    const bool small_blocks = img.format >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && img.format <= VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
    const bool bc4 = img.format == VK_FORMAT_BC4_UNORM_BLOCK || img.format == VK_FORMAT_BC4_SNORM_BLOCK;
    const uint32_t w = img.width, h = img.height;
    const uint64_t bytes = blocks ? uint64_t((w + 3) / 4) * ((h + 3) / 4) * (small_blocks || bc4 ? 8 : 16) : uint64_t(w) * h * 4;
    if (blocks && img.format > VK_FORMAT_BC7_SRGB_BLOCK) return false;  // ASTC and others: not here
    Scratch s;
    if (!make_scratch(s, w, h)) return s.destroy(d), false;
    static VkCommandPool pool = VK_NULL_HANDLE;
    static VkCommandBuffer cb = VK_NULL_HANDLE;
    static VkFence fence = VK_NULL_HANDLE;
    if (!pool) {
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pi.queueFamilyIndex = vk_queue_family();
        p_vkCreateCommandPool(d, &pi, nullptr, &pool);
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        p_vkAllocateCommandBuffers(d, &ai, &cb);
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        p_vkCreateFence(d, &fi, nullptr, &fence);
    }
    p_vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    p_vkBeginCommandBuffer(cb, &bi);
    const VkImageLayout back = img.layout;
    transition(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {w, h, 1};
    if (blocks) {
        p_vkCmdCopyImageToBuffer(cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s.buffer, 1, &r);
    } else {
        GpuImage dst;
        dst.image = s.image;
        dst.format = VK_FORMAT_R8G8B8A8_UNORM;
        transition(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1] = {int32_t(w), int32_t(h), 1};
        blit.dstSubresource = blit.srcSubresource;
        blit.dstOffsets[1] = blit.srcOffsets[1];
        p_vkCmdBlitImage(cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         1, &blit, VK_FILTER_NEAREST);
        transition(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        p_vkCmdCopyImageToBuffer(cb, s.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s.buffer, 1, &r);
    }
    transition(cb, img, back);
    p_vkEndCommandBuffer(cb);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    p_vkResetFences(d, 1, &fence);
    bool ok = false;
    void* p = nullptr;
    if (p_vkQueueSubmit(vk_queue(), 1, &si, fence) == VK_SUCCESS &&
        p_vkWaitForFences(d, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS &&
        p_vkMapMemory(d, s.buffer_memory, 0, VK_WHOLE_SIZE, 0, &p) == VK_SUCCESS) {
        out.assign(static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + bytes);
        p_vkUnmapMemory(d, s.buffer_memory);
        ok = true;
    }
    format = blocks ? img.format : VK_FORMAT_R8G8B8A8_UNORM;
    s.destroy(d);
    return ok;
}
}  // namespace

void debug_hud_note(uint64_t target, const std::vector<uint64_t>& textures) {
    if (target) g_hud_target_texture = target;
    for (uint64_t t : textures)
        if (std::find(g_hud_textures.begin(), g_hud_textures.end(), t) == g_hud_textures.end()) g_hud_textures.push_back(t);
}

void debug_hud_dump(uint64_t frame) {
    if (g_hud_textures.empty() && !g_hud_target_texture) return;
    std::vector<uint64_t> list = g_hud_textures;
    if (g_hud_target_texture) list.push_back(g_hud_target_texture);
    g_hud_textures.clear(), g_hud_target_texture = 0;
    std::string dir = plat::data_root() + "/frames";
    plat::make_dirs(dir);
    int written = 0;
    for (uint64_t texture : list) {
        GpuImage* img = image_of(texture);
        if (!img || !img->image || img->layout == VK_IMAGE_LAYOUT_UNDEFINED || !(img->aspect & VK_IMAGE_ASPECT_COLOR_BIT)) continue;
        std::vector<uint8_t> bytes;
        VkFormat format = VK_FORMAT_UNDEFINED;
        if (!read_image(*img, bytes, format)) continue;
        char name[64];
        std::snprintf(name, sizeof name, "/hud_%05llu_%llx.bin", (unsigned long long)frame, (unsigned long long)texture);
        if (FILE* f = plat::fopen_utf8(dir + name, "wb")) {
            const uint32_t head[4] = {img->width, img->height, uint32_t(format), uint32_t(bytes.size())};
            std::fwrite(head, 4, 4, f);
            std::fwrite(bytes.data(), 1, bytes.size(), f);
            std::fclose(f);
            written++;
        }
    }
    log("dump_hud: %d of %zu textures written to frames/hud_%05llu_*.bin", written, list.size(), (unsigned long long)frame);
}

}  // namespace nx::nvn
