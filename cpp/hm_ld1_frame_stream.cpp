#include "hm_ld1_sdk/hm_ld1_sdk.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace hm_ld1_gesture {
namespace {

constexpr char kMagic[4] = {'H', 'M', 'F', '1'};
constexpr uint32_t kFlagDepth = 1u << 0u;
constexpr uint32_t kFlagPointCloud = 1u << 1u;
constexpr uint32_t kFlagConfidence = 1u << 2u;

enum class CaptureProfile {
    Depth,
    PointCloud,
    Mixed,
};

struct DepthStats {
    uint16_t minValue = 0;
    uint16_t maxValue = 0;
    uint32_t validCount = 0;
};

bool ParseCaptureProfile(const std::string& value, CaptureProfile* profile) {
    if (profile == nullptr) {
        return false;
    }
    if (value == "depth") {
        *profile = CaptureProfile::Depth;
        return true;
    }
    if (value == "pointcloud") {
        *profile = CaptureProfile::PointCloud;
        return true;
    }
    if (value == "mixed") {
        *profile = CaptureProfile::Mixed;
        return true;
    }
    return false;
}

hm_ld1::UvcStreamProfile ToUvcProfile(CaptureProfile profile) {
    switch (profile) {
        case CaptureProfile::Depth:
            return hm_ld1::UvcStreamProfile::Depth40x30;
        case CaptureProfile::PointCloud:
            return hm_ld1::UvcStreamProfile::PointCloud160x120;
        case CaptureProfile::Mixed:
            return hm_ld1::UvcStreamProfile::Mixed120x90;
        default:
            return hm_ld1::UvcStreamProfile::PointCloud160x120;
    }
}

const char* CaptureProfileName(CaptureProfile profile) {
    switch (profile) {
        case CaptureProfile::Depth:
            return "depth";
        case CaptureProfile::PointCloud:
            return "pointcloud";
        case CaptureProfile::Mixed:
            return "mixed";
        default:
            return "unknown";
    }
}

DepthStats ComputeDepthStats(const std::vector<uint16_t>& depth) {
    DepthStats stats;
    stats.minValue = std::numeric_limits<uint16_t>::max();
    for (uint16_t value : depth) {
        if (value == 0) {
            continue;
        }
        stats.minValue = std::min(stats.minValue, value);
        stats.maxValue = std::max(stats.maxValue, value);
        ++stats.validCount;
    }
    if (stats.validCount == 0) {
        stats.minValue = 0;
        stats.maxValue = 0;
    }
    return stats;
}

uint16_t DepthFromPoint(const hm_ld1::Point3f& point) {
    if (point.z <= 0.0f || point.z > 65535.0f) {
        return 0;
    }
    return static_cast<uint16_t>(point.z + 0.5f);
}

void WriteBytes(const void* data, size_t size) {
    std::cout.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
}

template <typename T>
void WriteValue(const T& value) {
    WriteBytes(&value, sizeof(T));
}

void PrintUsage(const char* argv0) {
    std::cerr
        << "Usage: " << argv0
        << " [--uvc-device /dev/video0] [--profile pointcloud|mixed|depth]"
        << " [--max-frames 0] [--idle-timeout-ms 5000]\n"
        << "Streams HM-LD1 frames as fixed-size little-endian binary records on stdout.\n";
}

}  // namespace

int Main(int argc, char** argv) {
    std::string device = "/dev/video0";
    CaptureProfile profile = CaptureProfile::Mixed;
    int maxFrames = 0;
    int idleTimeoutMs = 5000;

    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--uvc-device" && index + 1 < argc) {
            device = argv[++index];
            continue;
        }
        if (argument == "--profile" && index + 1 < argc) {
            if (!ParseCaptureProfile(argv[++index], &profile)) {
                std::cerr << "Unsupported profile: " << argv[index] << "\n";
                PrintUsage(argv[0]);
                return 1;
            }
            continue;
        }
        if (argument == "--max-frames" && index + 1 < argc) {
            maxFrames = std::max(0, std::stoi(argv[++index]));
            continue;
        }
        if (argument == "--idle-timeout-ms" && index + 1 < argc) {
            idleTimeoutMs = std::max(1, std::stoi(argv[++index]));
            continue;
        }
        if (argument == "--help" || argument == "-h") {
            PrintUsage(argv[0]);
            return 0;
        }
        std::cerr << "Unknown or incomplete argument: " << argument << "\n";
        PrintUsage(argv[0]);
        return 1;
    }

    std::ios::sync_with_stdio(false);

    hm_ld1::CameraConfig config;
    config.transportType = hm_ld1::TransportType::Uvc;
    config.uvc.device = device;
    config.uvc.workingProfile = ToUvcProfile(profile);
    config.uvc.bootstrapCalibration = true;
    config.uvc.bootstrapProfile = hm_ld1::UvcStreamProfile::Mixed120x90;
    config.uvc.bootstrapTimeoutMs = 2000;

    hm_ld1::Camera camera;
    std::string error;
    if (!camera.Open(config, &error)) {
        std::cerr << "open failed: " << error << "\n";
        return 2;
    }

    std::cerr << "hm_ld1_frame_stream started"
              << " device=" << device
              << " profile=" << CaptureProfileName(profile)
              << " record=magic,seq,host_ns,width,height,valid,points,flags,min,max,depth,confidence,xyz\n";

    const auto idleTimeout = std::chrono::milliseconds(idleTimeoutMs);
    auto lastFrameTime = std::chrono::steady_clock::now();
    int writtenFrames = 0;

    while (maxFrames == 0 || writtenFrames < maxFrames) {
        hm_ld1::FrameSet frame;
        if (!camera.Poll(&frame, &error)) {
            std::cerr << "poll failed: " << error << "\n";
            return 3;
        }
        if (frame.empty()) {
            if (std::chrono::steady_clock::now() - lastFrameTime > idleTimeout) {
                std::cerr << "timed out waiting for measurement frame\n";
                return 4;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }

        uint32_t width = hm_ld1::kDepthWidth;
        uint32_t height = hm_ld1::kDepthHeight;
        std::vector<uint16_t> depth(hm_ld1::kDepthPointCount, 0);
        std::vector<uint16_t> confidence(hm_ld1::kDepthPointCount, 0);
        std::vector<hm_ld1::Point3f> points(hm_ld1::kDepthPointCount);
        uint32_t flags = 0;

        if (!frame.depth.empty() && frame.depth.width == hm_ld1::kDepthWidth && frame.depth.height == hm_ld1::kDepthHeight) {
            depth = frame.depth.data;
            flags |= kFlagDepth;
        }
        if (!frame.pointCloud.empty() && frame.pointCloud.width == hm_ld1::kDepthWidth && frame.pointCloud.height == hm_ld1::kDepthHeight) {
            points = frame.pointCloud.points;
            flags |= kFlagPointCloud;
            if ((flags & kFlagDepth) == 0) {
                for (size_t pointIndex = 0; pointIndex < points.size(); ++pointIndex) {
                    depth[pointIndex] = DepthFromPoint(points[pointIndex]);
                }
                flags |= kFlagDepth;
            }
        }
        if (!frame.confidence.empty() && frame.confidence.width == hm_ld1::kDepthWidth && frame.confidence.height == hm_ld1::kDepthHeight) {
            confidence = frame.confidence.values;
            flags |= kFlagConfidence;
        }

        if ((flags & kFlagDepth) == 0) {
            continue;
        }

        const DepthStats stats = ComputeDepthStats(depth);
        const uint32_t pointCount = (flags & kFlagPointCloud) != 0 ? hm_ld1::kDepthPointCount : 0;

        WriteBytes(kMagic, sizeof(kMagic));
        WriteValue(frame.sequence);
        WriteValue(frame.clock.hostMonotonicTimeNs);
        WriteValue(width);
        WriteValue(height);
        WriteValue(stats.validCount);
        WriteValue(pointCount);
        WriteValue(flags);
        WriteValue(stats.minValue);
        WriteValue(stats.maxValue);
        WriteBytes(depth.data(), depth.size() * sizeof(uint16_t));
        WriteBytes(confidence.data(), confidence.size() * sizeof(uint16_t));
        WriteBytes(points.data(), points.size() * sizeof(hm_ld1::Point3f));
        std::cout.flush();

        lastFrameTime = std::chrono::steady_clock::now();
        ++writtenFrames;
    }

    return 0;
}

}  // namespace hm_ld1_gesture

int main(int argc, char** argv) {
    return hm_ld1_gesture::Main(argc, argv);
}

