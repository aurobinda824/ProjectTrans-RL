#include "geometry/stats.hpp"
#include <numeric>
#include <algorithm>
#include <vector>
#include <functional>

namespace geometry {
namespace stats {

float total_area(const std::vector<shapes::Shape>& shapes) {
    return std::accumulate(shapes.begin(), shapes.end(), 0.0f, [](float sum, const shapes::Shape& s) {
        return sum + s.area();
    });
}

shapes::Shape* largest(const std::vector<shapes::Shape>& shapes) {
    shapes::Shape* best = nullptr;
    for (const auto& s : shapes) {
        if (!best || s.area() > best->area()) {
            best = const_cast<shapes::Shape*>(&s);
        }
    }
    return best;
}

std::vector<shapes::Shape> by_area(const std::vector<shapes::Shape>& shapes) {
    std::vector<shapes::Shape> result = shapes;
    std::sort(result.begin(), result.end(), [](const shapes::Shape& a, const shapes::Shape& b) {
        return a.area() < b.area();
    });
    return result;
}

std::vector<vector::Vec2> offsets(const std::vector<vector::Vec2>& points, const vector::Vec2& step) {
    std::vector<vector::Vec2> result;
    for (size_t i = 0; i < points.size(); ++i) {
        result.push_back(points[i] + step.scale(static_cast<float>(i)));
    }
    return result;
}

} // namespace stats
} // namespace geometry
