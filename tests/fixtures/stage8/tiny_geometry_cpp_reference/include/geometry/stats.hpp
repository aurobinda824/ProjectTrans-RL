#pragma once

#include <memory>
#include <vector>

#include "geometry/shapes.hpp"
#include "geometry/vector.hpp"

namespace geometry {
namespace stats {

using ShapePtr = std::shared_ptr<const geometry::shapes::Shape>;

double total_area(const std::vector<ShapePtr>& shapes);
ShapePtr largest(const std::vector<ShapePtr>& shapes);
std::vector<ShapePtr> by_area(const std::vector<ShapePtr>& shapes);
std::vector<geometry::vector::Vec2> offsets(const std::vector<geometry::vector::Vec2>& points,
                                            const geometry::vector::Vec2& step);

}  // namespace stats
}  // namespace geometry
