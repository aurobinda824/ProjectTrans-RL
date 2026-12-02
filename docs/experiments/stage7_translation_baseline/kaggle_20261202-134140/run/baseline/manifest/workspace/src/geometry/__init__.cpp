#include "geometry/__init__.hpp"
#include "geometry/shapes.hpp"
#include "geometry/stats.hpp"
#include "geometry/vector.hpp"

namespace geometry {

    // Forward declarations
    class Polygon;
    class Rectangle;
    class Shape;
    class Vec2;

    // Function implementations
    Shape largest(const std::vector<Shape>& shapes) {
        return geometry::largest(shapes);
    }

    double total_area(const std::vector<Shape>& shapes) {
        return geometry::total_area(shapes);
    }

} // namespace geometry
