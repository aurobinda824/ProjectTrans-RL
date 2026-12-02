#include "geometry/stats.hpp"
#include "geometry/shapes.hpp"
#include "geometry/vector.hpp"
#include <algorithm>
#include <numeric>
#include <vector>
#include <optional>
#include <string>
#include <stdexcept>

namespace geometry {
namespace stats {

float total_area(const std::vector<shapes::Shape*>& shapes) {
    float total = 0.0f;
    for (const auto* shape : shapes) {
        total += shape->area();
    }
    return total;
}

shapes::Shape* largest(const std::vector<shapes::Shape*>& shapes) {
    if (shapes.empty()) {
        return nullptr;
    }
    shapes::Shape* best = shapes[0];
    for (size_t i = 1; i < shapes.size(); ++i) {
        if (shapes[i]->area() > best->area()) {
            best = shapes[i];
        }
    }
    return best;
}

std::vector<shapes::Shape*> by_area(const std::vector<shapes::Shape*>& shapes) {
    std::vector<shapes::Shape*> result(shapes.begin(), shapes.end());
    std::sort(result.begin(), result.end(), [](const shapes::Shape* a, const shapes::Shape* b) {
        return a->area() < b->area();
    });
    return result;
}

std::vector<vec2::Vec2> offsets(const std::vector<vec2::Vec2>& points, const vec2::Vec2& step) {
    std::vector<vec2::Vec2> result;
    for (size_t i = 0; i < points.size(); ++i) {
        vec2::Vec2 scaled_step = step.scale(static_cast<float>(i));
        result.push_back(points[i] + scaled_step);
    }
    return result;
}

} // namespace stats
} // namespace geometry
