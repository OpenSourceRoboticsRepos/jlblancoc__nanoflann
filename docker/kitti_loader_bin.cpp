// Replacement for incrementalTests/kitti_loader.cpp of nanoflann-benchmark:
// reads the KITTI .bin scans directly instead of through MOLA/MRPT. Scans are
// moved dx metres per frame along +x, exactly as in the original. MOLA also
// lifts every point by 0.205 degrees (an intrinsic calibration correction of
// this sensor), so the same is done here.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "kitti_loader.h"

namespace
{
// Rotates p by the angle a (cosine, sine) in its own vertical plane, upwards.
std::array<float, 3> lift(const float* p, double cosA, double sinA)
{
    const double x = p[0], y = p[1], z = p[2];
    const double r = std::sqrt(x * x + y * y);
    if (r == 0) return {p[0], p[1], p[2]};
    const double scale = cosA - sinA * z / r;
    return {float(x * scale), float(y * scale), float(z * cosA + r * sinA)};
}
}  // namespace

FrameStream loadKitti(int maxFrames, float dx, float keepHalf)
{
    const char* base = std::getenv("KITTI_BASE_DIR");
    const char* seq  = std::getenv("KITTI_SEQ");
    if (base == nullptr || seq == nullptr) throw std::runtime_error("set KITTI_BASE_DIR, KITTI_SEQ");
    const double angle = 0.205 * 3.14159265358979323846 / 180;
    const double cosA = std::cos(angle), sinA = std::sin(angle);
    FrameStream  fs;
    fs.keepHalf = keepHalf;
    for (int i = 0; i < maxFrames; ++i)
    {
        char name[32];
        std::snprintf(name, sizeof(name), "%06d.bin", i);
        const std::string path = std::string(base) + "/sequences/" + seq + "/velodyne/" + name;
        std::FILE*        f    = std::fopen(path.c_str(), "rb");
        if (f == nullptr) throw std::runtime_error("cannot open " + path);
        const float ox = dx * static_cast<float>(i);
        Scan        s;
        float       v[4];
        while (std::fread(v, sizeof(float), 4, f) == 4)
        {
            const auto p = lift(v, cosA, sinA);
            s.push_back({p[0] + ox, p[1], p[2]});
        }
        std::fclose(f);
        fs.scans.push_back(std::move(s));
        fs.sensor.push_back({ox, 0.f, 0.f});
    }
    return fs;
}
