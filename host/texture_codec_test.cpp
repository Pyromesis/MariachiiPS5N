// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/astc_gpu_shaders.h"
#include "gpu/texture_codec.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace mariachii::gpu;
using codec::AstcFootprint;
using Bytes = std::vector<uint8_t>;

[[noreturn]] void Fail(const char* where, int status, int line) {
    std::fprintf(stderr, "Texture codec test line %d failed (%d) %s\n", line, status, where);
    std::exit(1);
}

#define CHECK(expr) do { if (!(expr)) Fail(#expr, -1, __LINE__); } while (false)
#define VK_CHECK(expr) do { const VkResult res_ = (expr); \
    if (res_ != VK_SUCCESS) Fail(#expr, res_, __LINE__); } while (false)

template<class T>
T Info(VkStructureType type) {
    T result{};
    result.sType = type;
    return result;
}

struct Device {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice dev{};
    VkQueue queue{};
    VkPhysicalDeviceMemoryProperties memory{};
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    VkDescriptorPool sets{};

    Device() {
        auto app = Info<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
        app.apiVersion = VK_API_VERSION_1_2;
        auto create = Info<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
        create.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&create, nullptr, &instance));
        uint32_t n{};
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &n, nullptr));
        CHECK(n != 0);
        std::vector<VkPhysicalDevice> devices(n);
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &n, devices.data()));
        physical = devices[0];
        unsigned domain, bus, slot, function;
        const char* select = std::getenv("MESA_VK_DEVICE_SELECT");
        if (select && std::sscanf(select, "pci:%x:%x:%x.%x", &domain, &bus, &slot, &function) == 4) {
            for (auto p : devices) {
                auto pci = Info<VkPhysicalDevicePCIBusInfoPropertiesEXT>(
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT);
                auto props = Info<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
                props.pNext = &pci;
                vkGetPhysicalDeviceProperties2(p, &props);
                if (pci.pciDomain == domain && pci.pciBus == bus && pci.pciDevice == slot &&
                    pci.pciFunction == function) physical = p;
            }
        }
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(physical, &props);
        std::printf("Texture codec GPU %s\n", props.deviceName);
        vkGetPhysicalDeviceMemoryProperties(physical, &memory);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, nullptr);
        std::vector<VkQueueFamilyProperties> families(n);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, families.data());
        uint32_t family = 0;
        while (family < n && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
        CHECK(family < n);
        const float priority = 1;
        auto qc = Info<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
        qc.queueCount = 1;
        qc.queueFamilyIndex = family;
        qc.pQueuePriorities = &priority;
        auto dc = Info<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
        dc.queueCreateInfoCount = 1;
        dc.pQueueCreateInfos = &qc;
        VK_CHECK(vkCreateDevice(physical, &dc, nullptr, &dev));
        vkGetDeviceQueue(dev, family, 0, &queue);
        auto pc = Info<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
        pc.queueFamilyIndex = family;
        pc.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK_CHECK(vkCreateCommandPool(dev, &pc, nullptr, &pool));
        auto ac = Info<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
        ac.commandPool = pool;
        ac.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(dev, &ac, &cmd));
        auto fc = Info<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
        VK_CHECK(vkCreateFence(dev, &fc, nullptr, &fence));
        const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3},
                                              {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2}};
        auto poolInfo = Info<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        poolInfo.maxSets = poolInfo.poolSizeCount = 2;
        poolInfo.pPoolSizes = sizes;
        VK_CHECK(vkCreateDescriptorPool(dev, &poolInfo, nullptr, &sets));
    }

    VkDeviceMemory Allocate(const VkMemoryRequirements& req, VkMemoryPropertyFlags mask) const {
        for (unsigned i = 0; i < memory.memoryTypeCount; ++i) {
            if (!(req.memoryTypeBits & (1u << i)) || (memory.memoryTypes[i].propertyFlags & mask) != mask)
                continue;
            auto ac = Info<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
            ac.allocationSize = req.size;
            ac.memoryTypeIndex = i;
            VkDeviceMemory mem{};
            VK_CHECK(vkAllocateMemory(dev, &ac, nullptr, &mem));
            return mem;
        }
        Fail("memory type", -1, __LINE__);
    }

    void Begin() const {
        VK_CHECK(vkResetCommandBuffer(cmd, 0));
        auto begin = Info<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &begin));
    }

    void Finish() const {
        VK_CHECK(vkEndCommandBuffer(cmd));
        auto submit = Info<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &submit, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 10'000'000'000ull));
        VK_CHECK(vkResetFences(dev, 1, &fence));
    }

    ~Device() {
        vkDestroyDescriptorPool(dev, sets, nullptr);
        vkDestroyCommandPool(dev, pool, nullptr);
        vkDestroyFence(dev, fence, nullptr);
        vkDestroyDevice(dev, nullptr);
        vkDestroyInstance(instance, nullptr);
    }
};

struct Memory {
    VkDevice dev;
    VkBuffer buf{};
    VkDeviceMemory mem{};
    uint8_t* data{};
    size_t length;

    Memory(const Device& d, size_t size) : dev(d.dev), length(size) {
        auto bc = Info<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
        bc.size = size;
        bc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VK_CHECK(vkCreateBuffer(dev, &bc, nullptr, &buf));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, buf, &req);
        mem = d.Allocate(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkBindBufferMemory(dev, buf, mem, 0));
        void* ptr{};
        VK_CHECK(vkMapMemory(dev, mem, 0, size, 0, &ptr));
        data = static_cast<uint8_t*>(ptr);
        std::memset(data, 0xaa, size);
    }

    ~Memory() {
        vkUnmapMemory(dev, mem);
        vkDestroyBuffer(dev, buf, nullptr);
        vkFreeMemory(dev, mem, nullptr);
    }
};

struct Atlas {
    VkDevice dev;
    VkImage img{};
    VkDeviceMemory mem{};
    VkImageView view{};
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    Atlas(const Device& d, VkExtent3D extent) : dev(d.dev) {
        auto ic = Info<VkImageCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO);
        ic.imageType = VK_IMAGE_TYPE_2D;
        ic.format = VK_FORMAT_R8G8B8A8_UNORM;
        ic.samples = VK_SAMPLE_COUNT_1_BIT;
        ic.extent = extent;
        ic.mipLevels = ic.arrayLayers = 1;
        ic.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VK_CHECK(vkCreateImage(dev, &ic, nullptr, &img));
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(dev, img, &req);
        mem = d.Allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkBindImageMemory(dev, img, mem, 0));
        auto vc = Info<VkImageViewCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO);
        vc.image = img;
        vc.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vc.format = ic.format;
        vc.subresourceRange = range;
        VK_CHECK(vkCreateImageView(dev, &vc, nullptr, &view));
    }

    void Transition(VkCommandBuffer cmd, VkImageLayout old, VkImageLayout next,
                    VkPipelineStageFlags from, VkPipelineStageFlags to,
                    VkAccessFlags write, VkAccessFlags read) const {
        auto barrier = Info<VkImageMemoryBarrier>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER);
        barrier.oldLayout = old;
        barrier.newLayout = next;
        barrier.srcAccessMask = write;
        barrier.dstAccessMask = read;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = img;
        barrier.subresourceRange = range;
        vkCmdPipelineBarrier(cmd, from, to, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    }

    ~Atlas() {
        vkDestroyImageView(dev, view, nullptr);
        vkDestroyImage(dev, img, nullptr);
        vkFreeMemory(dev, mem, nullptr);
    }
};

struct Program {
    VkDevice dev;
    VkDescriptorSetLayout dsl{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    VkDescriptorSet set{};
    uint32_t storage;

    Program(const Device& d, std::span<const uint32_t> shader, uint32_t bufferBinding)
        : dev(d.dev), storage(bufferBinding) {
        VkDescriptorSetLayoutBinding bindings[3]{};
        bindings[storage] = {storage, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[1-storage] = {1-storage, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        auto ds = Info<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        ds.pBindings = bindings;
        ds.bindingCount = storage == 0 ? 3 : 2;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &ds, nullptr, &dsl));
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 48};
        auto lc = Info<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
        lc.pushConstantRangeCount = lc.setLayoutCount = 1;
        lc.pPushConstantRanges = &range;
        lc.pSetLayouts = &dsl;
        VK_CHECK(vkCreatePipelineLayout(dev, &lc, nullptr, &layout));
        auto ac = Info<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        ac.descriptorPool = d.sets;
        ac.pSetLayouts = &dsl;
        ac.descriptorSetCount = 1;
        VK_CHECK(vkAllocateDescriptorSets(dev, &ac, &set));
        VkShaderModule module{};
        auto mc = Info<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
        mc.codeSize = shader.size_bytes();
        mc.pCode = shader.data();
        VK_CHECK(vkCreateShaderModule(dev, &mc, nullptr, &module));
        auto pc = Info<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
        pc.layout = layout;
        pc.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pc.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pc.stage.module = module;
        pc.stage.pName = "main";
        VK_CHECK(vkCreateComputePipelines(dev, {}, 1, &pc, nullptr, &pipeline));
        vkDestroyShaderModule(dev, module, nullptr);
    }

    void Run(VkCommandBuffer cmd, const Memory& buffer, const Atlas& atlas,
             std::span<const uint32_t> params, uint32_t x, uint32_t y, uint32_t z,
             const Memory* linear = nullptr) const {
        VkDescriptorImageInfo image{{}, atlas.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo buf{buffer.buf, 0, buffer.length};
        VkWriteDescriptorSet writes[3]{};
        for (auto& w : writes) {
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = set;
            w.descriptorCount = 1;
        }
        writes[0].dstBinding = storage;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[0].pBufferInfo = &buf;
        writes[1].dstBinding = 1-storage;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[1].pImageInfo = &image;
        VkDescriptorBufferInfo direct{};
        if (linear) {
            direct = {linear->buf, 0, linear->length};
            writes[2].dstBinding = 2;
            writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[2].pBufferInfo = &direct;
        }
        vkUpdateDescriptorSets(dev, linear ? 3 : 2, writes, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, uint32_t(params.size_bytes()), params.data());
        vkCmdDispatch(cmd, (x+7)/8, (y+7)/8, z);
    }

    ~Program() {
        vkDestroyPipeline(dev, pipeline, nullptr);
        vkDestroyPipelineLayout(dev, layout, nullptr);
        vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    }
};

constexpr AstcFootprint footprints[] = {
    {4,4}, {5,4}, {5,5}, {6,5}, {6,6}, {8,5}, {8,6}, {8,8},
    {10,5}, {10,6}, {10,8}, {10,10}, {12,10}, {12,12}
};

void Compare(const char* stage, const Memory& result, const Bytes& expected, uint32_t pixelsPerRow) {
    CHECK(result.length == expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        if (result.data[i] == expected[i]) continue;
        std::fprintf(stderr, "%s byte %zu, texel (%zu,%zu) channel %zu, CPU=%u GPU=%u\n",
                     stage, i, i/4%pixelsPerRow, i/4/pixelsPerRow, i%4, expected[i], result.data[i]);
        Fail(stage, 1, __LINE__);
    }
}

struct Fixture {
    Device d;
    Program astc{d, kAstcDecoderSpv, 0}, bc3{d, kBcEncoderSpv, 1};
    uint64_t decoded = 0, encoded = 0;

    void Test(AstcFootprint fp, uint32_t w, uint32_t h, uint32_t layers, bool srgb,
              std::span<const uint8_t> input, bool wide = false) {
        const uint32_t nx = (w + fp.x-1)/fp.x, ny = (h + fp.y-1)/fp.y;
        const uint32_t cols = (w+3)/4, rows = (h+3)/4;
        const uint32_t stride = cols*rows*16;
        const uint32_t pitchX = (fp.x*nx+15)&~15u, pitchY = (fp.y*ny+15)&~15u;
        const uint32_t tiles = layers == 1 ? 1 : 2;
        const VkExtent3D extent{pitchX*tiles+9, pitchY*((layers+tiles-1)/tiles)+11, 1};
        constexpr uint32_t left = 5, top = 7, offset8 = 3;
        CHECK(input.size() == 16*nx*ny*layers);
        Memory src(d, input.size()), colors(d, 4*extent.width*extent.height);
        Memory compressed(d, offset8*8 + stride*layers + 32);
        Memory linear(d, offset8*8 + (wide ? 8*w*h*layers : 0) + 32);
        Bytes expected16(linear.length, 0xaa);
        std::memcpy(src.data, input.data(), input.size());
        Atlas atlas(d, extent);
        Bytes expected(colors.length, 0), blocks(compressed.length, 0xaa), rgba(4*w*h);
        for (uint32_t layer = 0; layer < layers; ++layer) {
            const auto slice = input.subspan(layer*nx*ny*16, nx*ny*16);
            if (wide) {
                CHECK(codec::DecodeAstc16(slice, fp, w, h,
                      std::span(expected16).subspan(8*(offset8+layer*w*h), 8*w*h)));
                continue;
            }
            CHECK(codec::DecodeAstc(slice, fp, w, h, srgb, rgba));
            CHECK(codec::EncodeBc3(rgba, w, h, std::span(blocks).subspan(8*offset8+layer*stride, stride)));
            for (uint32_t row = 0; row < h; ++row) {
                const size_t y = row + top + (layer/tiles)*pitchY;
                const size_t x = left + (layer%tiles)*pitchX;
                std::memcpy(&expected[4*(y*extent.width + x)], &rgba[4*w*row], 4*w);
            }
        }
        const uint32_t decode[] = {fp.x, fp.y, offset8, nx, left, ny, top, w | (h << 16),
                                   pitchX, pitchY, tiles, wide ? 2u : uint32_t(srgb)};
        const uint32_t encode[] = {cols, rows, w, h, 1, offset8, left, top, pitchX, pitchY, tiles};
        d.Begin();
        constexpr auto transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
        constexpr auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        constexpr auto general = VK_IMAGE_LAYOUT_GENERAL;
        atlas.Transition(d.cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, transfer, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        const VkClearColorValue zero{};
        vkCmdClearColorImage(d.cmd, atlas.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &atlas.range);
        atlas.Transition(d.cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, general, transfer, compute,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        astc.Run(d.cmd, src, atlas, decode, nx, ny, layers, &linear);
        atlas.Transition(d.cmd, general, general, compute, compute,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        if (!wide) bc3.Run(d.cmd, compressed, atlas, encode, cols, rows, layers);
        atlas.Transition(d.cmd, general, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, compute | transfer, transfer,
                         VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = extent;
        vkCmdCopyImageToBuffer(d.cmd, atlas.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, colors.buf, 1, &copy);
        auto barrier = Info<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(d.cmd, transfer | compute, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier,
                             0, nullptr, 0, nullptr);
        d.Finish();
        Compare("ASTC", colors, expected, extent.width);
        Compare("BC3", compressed, blocks, cols*4);
        Compare("RGBA16", linear, expected16, w*2);
        decoded += w*h*layers;
        if (!wide) encoded += cols*rows*layers;
    }
};

constexpr std::array<uint8_t,16> rampBlock{
    0x51,0x42,0x07,0x06,0x0a,0x3a,0xfe,0xf9,0x01,0x52,0xb9,0xfc,0xf6,0x99,0x28,0x30
};
constexpr std::array<uint8_t,16> constantBlock{
    0xfc,0xfd,0xff,0xff,0xff,0xff,0xff,0xff,0x08,0xf0,0x01,0x80,0xff,0x20,0x00,0x77
};

void Scalar() {
    static_assert(codec::Storage({4,4}, 64, 64, 1, false).wide);
    static_assert(!codec::Storage({8,8}, 128, 128, 1, true).bc3);
    static_assert(codec::Storage({4,4}, 512, 512, 1, true).bc3);
    static_assert(codec::Storage({4,4}, 128, 128, 2, false).bc3);
    Bytes pixels(4*4*4, 47);
    Bytes linear(8*4*4);
    CHECK(!codec::DecodeAstc16(constantBlock, {4,4}, 4, 4, pixels));
    CHECK(codec::DecodeAstc16(constantBlock, {4,4}, 4, 4, linear));
    constexpr uint8_t sampled[8]{0x00,0xf0, 0x00,0x80, 0xf8,0x20, 0x00,0x77};
    for (size_t i = 0; i < linear.size(); ++i) CHECK(linear[i] == sampled[i%8]);
    auto endpoints = constantBlock;
    for (unsigned i = 0; i < 8; ++i) endpoints[8+i] = i < 2 ? 0xff : 0;
    CHECK(codec::DecodeAstc16(endpoints, {4,4}, 4, 4, linear));
    for (size_t i = 0; i < linear.size(); ++i) CHECK(linear[i] == (i%8 < 2 ? 255 : 0));
    const Bytes sentinel = pixels;
    CHECK(!codec::DecodeAstc(rampBlock, {3,4}, 4, 4, false, pixels));
    CHECK(!codec::DecodeAstc(rampBlock, {4,4}, 0, 4, false, pixels));
    CHECK(!codec::DecodeAstc(rampBlock, {4,4}, UINT32_MAX, UINT32_MAX, false, pixels));
    CHECK(!codec::DecodeAstc(rampBlock, {4,4}, 5, 2, false, pixels));
    CHECK(!codec::DecodeAstc(rampBlock, {4,4}, 4, 4, false, std::span(pixels).first(63)));
    CHECK(!codec::EncodeBc3(pixels, 4, 4, std::span(pixels).first(15)));
    CHECK(pixels == sentinel);
    CHECK(codec::DecodeAstc(rampBlock, {4,4}, 4, 4, false, pixels));
    CHECK(pixels[8] == 0 && pixels[11] == 255 && pixels[14] == 1);
    CHECK(codec::DecodeAstc(rampBlock, {4,4}, 4, 4, true, pixels));
    CHECK(pixels[8] == 1 && pixels[11] == 254);
    CHECK(codec::DecodeAstc(constantBlock, {4,4}, 4, 4, true, pixels));
    for (size_t i = 0; i < pixels.size(); ++i) CHECK(pixels[i] == constantBlock[9+2*(i%4)]);
    auto bad = constantBlock;
    bad[1] = 0xff;
    CHECK(codec::DecodeAstc(bad, {4,4}, 4, 4, true, pixels));
    for (size_t i = 0; i < pixels.size(); ++i) CHECK(pixels[i] == (i%4 == 1 ? 0 : 255));
    std::array<uint8_t,16> compressed{};
    CHECK(codec::EncodeBc3(pixels, 4, 4, compressed));
    CHECK(compressed[0] == 255 && compressed[1] == 255);
    CHECK(compressed[8] == 0x1f && compressed[9] == 0xf8 && compressed[10] == 0x1f && compressed[11] == 0xf8);
    std::fill(pixels.begin(), pixels.end(), 0);
    for (unsigned i = 0; i < 16; ++i) pixels[4*i+3] = uint8_t(255 - (i%8*255+3)/7);
    CHECK(codec::EncodeBc3(pixels, 4, 4, compressed));
    uint64_t packed{};
    std::memcpy(&packed, compressed.data(), 8);
    constexpr uint8_t indices[] = {0,2,3,4,5,6,7,1};
    for (unsigned i = 0; i < 16; ++i) CHECK(((packed >> (16+i*3)) & 7u) == indices[i%8]);

    // Lock in hardware-exact UNORM16 void-extent and HDR-rejected LDR decode behavior.
    static_assert(codec::Storage({4,4}, 32, 32, 1, false).wide && !codec::Storage({4,4}, 32, 32, 1, false).bc3);
    static_assert(codec::Storage({4,4}, 64, 64, 1, false).wide && !codec::Storage({4,4}, 64, 64, 1, false).bc3);
    constexpr std::array<uint8_t,16> unormVoidBlock{
        0xfc,0xfd,0xff,0xff,0xff,0xff,0xff,0xff,0x00,0x00,0x00,0x38,0x00,0x3c,0xff,0xff
    };
    CHECK(codec::DecodeAstc16(unormVoidBlock, {4,4}, 4, 4, linear));
    constexpr uint16_t expectVoidU16[4]{0x0000u, 0x3800u, 0x3c00u, 0xffffu};
    constexpr uint32_t expectVoidF32Bits[4]{0x00000000u, 0x3e6000e0u, 0x3e7000f0u, 0x3f800000u};
    for (size_t i = 0; i < 16; ++i) {
        for (size_t ch = 0; ch < 4; ++ch) {
            uint16_t lane = 0;
            std::memcpy(&lane, &linear[8*i + 2*ch], 2);
            CHECK(lane == expectVoidU16[ch]);
            const float f = static_cast<float>(lane) / 65535.0f;
            uint32_t bits = 0;
            std::memcpy(&bits, &f, 4);
            CHECK(bits == expectVoidF32Bits[ch]);
        }
    }
    constexpr std::array<uint8_t,16> hdrVoidBlock{
        0xfc,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x00,0x20,0x00,0x38,0x00,0x3c,0x00,0x3c
    };
    CHECK(codec::DecodeAstc16(hdrVoidBlock, {4,4}, 4, 4, linear));
    for (size_t i = 0; i < 16; ++i) {
        uint16_t rgba16[4]{};
        std::memcpy(rgba16, &linear[8*i], 8);
        CHECK(rgba16[0] == 0xffffu && rgba16[1] == 0x0000u && rgba16[2] == 0xffffu && rgba16[3] == 0xffffu);
    }
    CHECK(codec::DecodeAstc(hdrVoidBlock, {4,4}, 4, 4, false, pixels));
    for (size_t i = 0; i < pixels.size(); ++i) CHECK(pixels[i] == (i%4 == 1 ? 0 : 255));
}

void Generated(Fixture& fixture) {
    uint32_t state = 0x438110edu;
    for (auto fp : footprints) {
        constexpr uint32_t nx = 25, ny = 33, layers = 3;
        Bytes blocks(nx*ny*layers*16);
        for (size_t i = 0; i < blocks.size()/16; ++i) {
            auto* data = blocks.data()+16*i;
            for (unsigned j = 0; j < 16; ++j) {
                state = state*1664525u + 1013904223u;
                data[j] = static_cast<uint8_t>(state >> 24);
            }
            // Every mode, plus single- and dual-plane 4x4 grids with varied endpoints.
            uint32_t mode = i < 2048 ? uint32_t(i) : 0x42u | (i % 2 ? 1024u : 0u);
            data[0] = uint8_t(mode);
            data[1] = uint8_t((data[1] & 0xf8) | (mode >> 8));
        }
        fixture.Test(fp, nx*fp.x - 1, ny*fp.y - 3, layers, false, blocks, true);
        fixture.Test(fp, 1, 1, 1, false, constantBlock, true);
        for (bool srgb : {false, true}) {
            fixture.Test(fp, nx*fp.x - 1, ny*fp.y - 3, layers, srgb, blocks);
            fixture.Test(fp, 1, 1, 1, srgb, constantBlock);
        }
    }
    fixture.Test({4,4}, 4, 4, 1, true, rampBlock);
    constexpr std::array<uint8_t,16> unormVoidBlock{
        0xfc,0xfd,0xff,0xff,0xff,0xff,0xff,0xff,0x00,0x00,0x00,0x38,0x00,0x3c,0xff,0xff
    };
    constexpr std::array<uint8_t,16> hdrVoidBlock{
        0xfc,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x00,0x20,0x00,0x38,0x00,0x3c,0x00,0x3c
    };
    fixture.Test({4,4}, 4, 4, 1, false, unormVoidBlock, true);
    fixture.Test({4,4}, 4, 4, 1, false, hdrVoidBlock, true);
}

// Optional synthetic reference files for an extended local sweep.
void File(Fixture& fixture, const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    CHECK(f != nullptr);
    uint8_t info[16]{};
    CHECK(std::fread(info, 1, 16, f) == 16);
    CHECK(info[0] == 0x13 && info[1] == 0xab && info[2] == 0xa1 && info[3] == 0x5c);
    CHECK(info[6] == 1 && !info[9] && !info[12] && info[13] == 1 && !info[14] && !info[15]);
    const AstcFootprint fp{info[4],info[5]};
    CHECK(fp.Valid());
    const unsigned w = info[7] + (unsigned(info[8]) << 8), h = info[10] + (unsigned(info[11]) << 8);
    CHECK(w && h && w <= 4096 && h <= 4096);
    Bytes data(((w+fp.x-1)/fp.x)*((h+fp.y-1)/fp.y)*16);
    CHECK(std::fread(data.data(), 1, data.size(), f) == data.size());
    CHECK(std::fgetc(f) == EOF);
    CHECK(std::fclose(f) == 0);
    fixture.Test(fp,w,h,1,false,data,true);
    for (bool srgb : {false, true}) fixture.Test(fp,w,h,1,srgb,data);
}
} // namespace

int main(int argc, char** argv) {
    Scalar();
    if (argc == 2 && std::strcmp(argv[1], "--scalar") == 0) return 0;
    Fixture fixture;
    Generated(fixture);
    for (int arg = 1; arg < argc; ++arg) File(fixture, argv[arg]);
    std::printf("Matched %llu RGBA texels and %llu BC3 blocks, including atlas guards\n",
                static_cast<unsigned long long>(fixture.decoded),
                static_cast<unsigned long long>(fixture.encoded));
}
