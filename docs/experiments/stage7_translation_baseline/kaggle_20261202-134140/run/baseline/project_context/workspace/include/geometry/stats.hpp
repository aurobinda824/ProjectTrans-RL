#pragma once

namespace geometry {
namespace stats {

float total_area(const std::vector<shapes::Shape*>& shapes);
shapes::Shape* largest(const std::vector<shapes::Shape*>& shapes);
std::vector<shapes::Shape*> by_area(const std::vector<shapes::Shape*>& shapes);
std::vector<vec2::Vec2> offsets(const std::vector<vec2::Vec2>& points, const vec2::Vec2& step);

} // namespace stats
} // namespace geometry
