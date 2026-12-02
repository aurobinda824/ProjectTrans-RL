#pragma once

#include "geometry/stats.hpp"
#include "geometry/shapes.hpp"
#include "geometry/vector.hpp"

namespace geometry {
namespace stats {

float total_area(const std::vector<shapes::Shape>& shapes);
shapes::Shape* largest(const std::vector<shapes::Shape>& shapes);
std::vector<shapes::Shape> by_area(const std::vector<shapes::Shape>& shapes);
std::vector<vector::Vec2> offsets(const std::vector<vector::Vec2>& points, const vector::Vec2& step);

} // namespace stats
} // namespace geometry
