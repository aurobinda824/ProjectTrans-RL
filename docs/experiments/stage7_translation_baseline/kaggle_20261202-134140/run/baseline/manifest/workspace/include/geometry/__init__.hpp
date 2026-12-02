#pragma once

namespace geometry {
    // Forward declarations
    class Polygon;
    class Rectangle;
    class Shape;
    class Vec2;
    
    // Function declarations
    Shape largest(const std::vector<Shape>&);
    double total_area(const std::vector<Shape>&);
}
