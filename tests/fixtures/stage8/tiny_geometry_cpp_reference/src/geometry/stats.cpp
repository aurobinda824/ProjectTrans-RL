#include "geometry/stats.hpp"

#include <algorithm>

namespace geometry {
namespace stats {

double total_area(const std::vector<ShapePtr>& shapes) {
    double total = 0.0;
    for (const auto& s : shapes) total += s->area();
    return total;
}

ShapePtr largest(const std::vector<ShapePtr>& shapes) {
    ShapePtr best;
    for (const auto& s : shapes) {
        if (!best || s->area() > best->area()) best = s;
    }
    return best;
}

std::vector<ShapePtr> by_area(const std::vector<ShapePtr>& shapes) {
    std::vector<ShapePtr> out(shapes);
    std::stable_sort(out.begin(), out.end(), [](const ShapePtr& a, const ShapePtr& b) { return a->area() < b->area(); });
    return out;
}

std::vector<geometry::vector::Vec2> offsets(const std::vector<geometry::vector::Vec2>& points,
                                            const geometry::vector::Vec2& step) {
    std::vector<geometry::vector::Vec2> out;
    out.reserve(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) out.push_back(points[i] + step.scale(static_cast<double>(i)));
    return out;
}

}  // namespace stats
}  // namespace geometry
