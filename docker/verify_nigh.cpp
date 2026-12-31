// SE(3): checks the baseline "nigh" against an exhaustive search under its own
// metric, and counts how often its nearest pose is also nearest for nanoflann.
//
// nigh's SO(3) distance is acos|<p,q>|, i.e. HALF the rotation angle. The
// agreement is therefore given for ||dt|| + half angle (nigh) and for
// ||dt|| + full angle.
//
// CSV on stdout: test,space,N,metric,value

// clang-format off
#include <utility>  // before nigh, which uses std::exchange without including it
// clang-format on

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <nanoflann.hpp>
#include <nigh/kdtree_batch.hpp>
#include <nigh/se3_space.hpp>
#include <random>
#include <tuple>
#include <vector>

namespace nigh = unc::robotics::nigh;

namespace
{
using Pose = std::array<double, 7>;  // x y z qx qy qz qw

struct Cloud
{
    std::vector<Pose> p;
    size_t            kdtree_get_point_count() const { return p.size(); }
    double            kdtree_get_pt(size_t i, size_t k) const { return p[i][k]; }
    template <class B>
    bool kdtree_get_bbox(B&) const
    {
        return false;
    }
};

std::vector<Pose> random_poses(size_t n, unsigned seed)
{
    std::mt19937_64                        g(seed);
    std::normal_distribution<double>       gauss(0, 1);
    std::uniform_real_distribution<double> u(-10, 10);
    std::vector<Pose>                      out(n);
    for (auto& p : out)
    {
        for (int k = 0; k < 3; ++k) p[k] = u(g);
        double s = 0;
        for (int k = 3; k < 7; ++k)
        {
            p[k] = gauss(g);
            s += p[k] * p[k];
        }
        for (int k = 3; k < 7; ++k) p[k] /= std::sqrt(s);
    }
    return out;
}

double translation(const Pose& a, const Pose& b)
{
    return std::sqrt(
        (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
        (a[2] - b[2]) * (a[2] - b[2]));
}

// Half of the rotation angle between two poses.
double half_angle(const Pose& a, const Pose& b)
{
    const double c = a[3] * b[3] + a[4] * b[4] + a[5] * b[5] + a[6] * b[6];
    return std::acos(std::min(1.0, std::fabs(c)));
}

struct Node
{
    std::tuple<Eigen::Quaterniond, Eigen::Vector3d> s;
    size_t                                          idx;
};
struct Key
{
    const std::tuple<Eigen::Quaterniond, Eigen::Vector3d>& operator()(const Node& n) const
    {
        return n.s;
    }
};

std::tuple<Eigen::Quaterniond, Eigen::Vector3d> state(const Pose& p)
{
    return {Eigen::Quaterniond(p[6], p[3], p[4], p[5]), Eigen::Vector3d(p[0], p[1], p[2])};
}
}  // namespace

int main()
{
    const size_t Q = 2000;
    for (size_t n : {1000, 10000, 100000})
    {
        Cloud      c{random_poses(n, unsigned(5 + n))};
        const auto q = random_poses(Q, 99);

        using Metric = nanoflann::Manifold_Adaptor<nanoflann::SE3, double, Cloud>;
        nanoflann::KDTreeSingleIndexAdaptor<Metric, Cloud, 7, size_t> tree(
            7, c, nanoflann::KDTreeSingleIndexAdaptorParams(10));
        nigh::Nigh<
            Node, nigh::metric::SE3Space<double>, Key, nigh::NoThreadSafety, nigh::KDTreeBatch<>>
            nn;
        for (size_t i = 0; i < n; ++i) nn.insert(Node{state(c.p[i]), i});

        size_t exact = 0, sameHalf = 0, sameFull = 0;
        for (const auto& qi : q)
        {
            double bh = 1e300, bf = 1e300;
            size_t ih = 0, jf = 0, ours = 0;
            double d = 0;
            for (size_t i = 0; i < n; ++i)
            {
                const double t = translation(qi, c.p[i]);
                const double h = half_angle(qi, c.p[i]);
                if (t + h < bh)
                {
                    bh = t + h;
                    ih = i;
                }
                if (t + 2 * h < bf)
                {
                    bf = t + 2 * h;
                    jf = i;
                }
            }
            const auto r = nn.nearest(state(qi));
            if (r) exact += r->first.idx == ih && std::fabs(r->second - bh) <= 1e-7 * (1 + bh);
            tree.knnSearch(qi.data(), 1, &ours, &d);
            sameHalf += ours == ih;
            sameFull += ours == jf;
        }
        std::printf("nigh,SE3,%zu,recall_own_metric,%.4f\n", n, double(exact) / Q);
        std::printf("nigh,SE3,%zu,agreement_half_angle,%.4f\n", n, double(sameHalf) / Q);
        std::printf("nigh,SE3,%zu,agreement_full_angle,%.4f\n", n, double(sameFull) / Q);
        std::fflush(stdout);
    }
    return 0;
}
